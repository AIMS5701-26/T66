# SPDX-License-Identifier: MIT AND LicenseRef-MITNC-1.0 AND LicenseRef-Team66-Reservation
# Copyright (c) 2026 CUHK AIMS5701 Team66 (2026-Term1)
"""Rebuild the report comparisons from archived responses, without running models."""

import csv
from collections import Counter, defaultdict
from pathlib import Path
from statistics import mean

import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch

from exp2_plot import DESCRIPTIONS, prepare as prepare_simple
from utils.api import MODELS
from utils.experiment_io import write_csv
from utils.plot_style import COLORS
from utils.retrieval import RULES


ROOT = Path(__file__).resolve().parent
DATASETS = {3: 'MetaTool', 4: 'ToolRet', 5: 'BFCL'}
POOLS = ('original', 'expanded')


def read(path):
    """Read an archived CSV, with or without a BOM."""
    with path.open(encoding='utf-8-sig', newline='') as stream:
        return list(csv.DictReader(stream))


def compare(rows, name):
    """Pair all methods by question and model. Count retrieval once per question."""
    groups = defaultdict(dict)
    for row in rows:
        group = groups[row['variant'], row['method']]
        key = (row['case_id'], row['model'])
        if key in group or row['correct'] not in ('True', 'False'):
            raise ValueError(f'Invalid response for {name} {key}')
        group[key] = row

    cases = sorted({r['case_id'] for r in rows})
    expected = {(case, model) for case in cases for model in MODELS}
    if len(cases) != 10 or len(rows) != len(expected) * len(POOLS) * len(RULES):
        raise ValueError(f'Incomplete experiment for {name}')

    results = []
    for pool in POOLS:
        full = groups[pool, 'B0']
        for method in RULES:
            group = groups[pool, method]
            if group.keys() != expected:
                raise ValueError(f'Unpaired responses for {name} {pool} {method}')
            for case in cases:
                offered = [group[case, model] for model in MODELS]
                lists = {(r['candidates'], r['size'], r['hit'], r['fallback']) for r in offered}
                r = offered[0]
                if len(lists) != 1 or r['hit'] not in ('True', 'False'):
                    raise ValueError(f'Inconsistent shortlist for {name} {case}')
                base = [full[case, model] for model in MODELS]
                results.append(dict(
                    dataset=name, pool=pool, method=method, case_id=case,
                    size=int(r['size']), hit=r['hit'] == 'True', fallback=r['fallback'],
                    correct=sum(x['correct'] == 'True' for x in offered),
                    b0_correct=sum(x['correct'] == 'True' for x in base),
                    tokens=mean(int(x['prompt_tokens']) for x in offered)))
    return results


def summarize(cases):
    """Aggregate ten questions and fifty responses per method and pool."""
    groups = defaultdict(list)
    for case in cases:
        groups[case['dataset'], case['pool'], case['method']].append(case)
    result = {}
    for key, rows in groups.items():
        name, pool, method = key
        result[key] = dict(
            dataset=name, pool=pool, method=method,
            hits=sum(r['hit'] for r in rows), correct=sum(r['correct'] for r in rows),
            b0_correct_on_misses=sum(r['b0_correct'] for r in rows if not r['hit']),
            mean_size=mean(r['size'] for r in rows), fallbacks=sum(bool(r['fallback']) for r in rows),
            mean_prompt_tokens=round(mean(r['tokens'] for r in rows), 2))
    return result


def refusals():
    """Break down the 600 no-tool responses per description by question."""
    questions = read(ROOT / 'exp1&2_input_c.csv')
    rows = read(ROOT / 'results' / 'exp2-result.csv')
    result = []
    for question in questions:
        if question['gold'] != 'NONE':
            continue
        case = question['case_id']
        for variant in ('D0', 'D1', 'D2'):
            group = [r for r in rows if r['case_id'] == case and r['condition'].split('/')[1] == variant]
            if len(group) != 150 or len({(r['condition'], r['model']) for r in group}) != 150:
                raise ValueError(f'Incomplete or duplicate responses for {case} {variant}')
            result.append(dict(case_id=case, variant=variant, n=len(group),
                               correct_none=sum(r['outcome'] == 'correct_none' for r in group)))
    return result


def sessions():
    """Use valid sessions for both the score and the cumulative request cost."""
    rows = read(ROOT / 'results' / 'exp6-result.csv')
    result = []
    for method in RULES:
        group = [r for r in rows if r['method'] == method]
        valid = [r for r in group if r['score'] != '']
        if len(group) != 40 or len({(r['case_id'], r['model']) for r in group}) != 40:
            raise ValueError(f'Incomplete or duplicate sessions for {method}')
        result.append(dict(method=method, valid=len(valid),
                           exact=sum(r['outcome'] == 'correct_set' for r in valid),
                           mean_score=mean(float(r['score']) for r in valid),
                           mean_requests=mean(int(r['requests']) for r in valid),
                           mean_input_tokens=mean(int(r['input_tokens']) for r in valid)))
    return result


def simple_figure():
    """Align Exp2 accuracy across descriptions with input length at the middle setting."""
    data = prepare_simple(read(ROOT / 'results' / 'exp2-summary.csv'))
    methods = list(RULES)
    values = [[data[m, d]['accuracy'] for d in DESCRIPTIONS] for m in methods]
    tokens = [data[m, 'D1']['mean_prompt_tokens'] for m in methods]
    fig, (acc, cost) = plt.subplots(1, 2, sharey=True, figsize=(11, 4.9))
    fig.subplots_adjust(left=.085, right=.97, top=.79, bottom=.08, wspace=.09)
    acc.imshow(values, cmap='Blues', vmin=.84, vmax=.97, aspect='auto')
    acc.set_xticks([0, 1, 2], ['Summary', 'Summary\n+ Distinction',
                              'Summary + Distinction\n+ Boundary'], fontsize=10)
    acc.xaxis.tick_top()
    acc.set_yticks(range(len(methods)), methods)
    acc.get_yticklabels()[-1].set_weight('bold')
    for i, row in enumerate(values):
        for j, value in enumerate(row):
            ink = 'white' if value >= .922 else '#102749'
            acc.text(j, i, f'{value:.2%}', ha='center', va='center', color=ink,
                     weight='bold' if methods[i] == 'Ours' else 'normal')
        acc.axhline(i + .5, color='white', lw=1.2)
    for j in (.5, 1.5):
        acc.axvline(j, color='white', lw=1.2)
    colors = [COLORS[0] if m == 'Ours' else COLORS[1] for m in methods]
    bars = cost.barh(range(len(methods)), tokens, color=colors, height=.62)
    cost.bar_label(bars, labels=[f'{t:,.2f}' for t in tokens], padding=5)
    cost.set_xlim(0, max(tokens) * 1.23)
    cost.set_title('Summary + Distinction', fontsize=10, pad=8)
    for ax, label in [(acc, 'Final accuracy'), (cost, 'Mean input tokens per request')]:
        ax.text(.5, 1.20, label, transform=ax.transAxes, ha='center', weight='bold', fontsize=13)
        ax.tick_params(length=0, pad=6)
        ax.spines[:].set_visible(False)
    return fig


def selection_figure():
    """Show the single-tool decision path and the two separate measurements."""
    fig, ax = plt.subplots(figsize=(11, 3.25))
    fig.subplots_adjust(left=0, right=1, top=1, bottom=0)
    ax.set(xlim=(0, 11), ylim=(0, 3.25))
    ax.axis('off')
    for x, title in [(1.85, '1    Prepare candidates'), (5.3, '2    Ask the model'),
                     (9.0, '3    Check against the label')]:
        ax.text(x, 2.96, title, ha='center', weight='bold', color='#172845', fontsize=12)

    def box(x, y, w, title, detail, color='#edf3fa', ink='#19345a'):
        """Draw a two-line step in the workflow."""
        ax.add_patch(FancyBboxPatch((x-w/2, y-.36), w, .72, boxstyle='round,pad=0.02',
                                    facecolor=color, edgecolor='none', zorder=2))
        ax.text(x, y+.09, title, weight='bold', color=ink, ha='center', fontsize=11)
        ax.text(x, y-.18, detail, color=ink, ha='center', fontsize=10)

    box(1.85, 2.34, 3.25, 'B0  ·  Full pool', 'Show every tool')
    box(1.85, 1.42, 3.25, 'B1–B4  ·  Fixed size', 'Keep the top 3 or 5')
    box(1.85, .50, 3.25, 'Ours  ·  Adaptive size', 'Use the B2 score gap or top 5', COLORS[0], 'white')
    box(5.3, 2.0, 2.55, 'Candidate list', 'Preset display order')
    box(5.3, .84, 2.55, 'Model response', 'One tool ID or NONE')
    box(9, 2.0, 3.45, 'Coverage', 'Is the target in the list?', '#dff4ee', '#14564d')
    box(9, .84, 3.45, 'Final accuracy', 'Does the answer match?', '#dff4ee', '#14564d')
    ax.plot([3.48, 3.72, 3.72, 3.48], [2.34, 2.34, .5, .5], color='#607893', lw=1.3)
    ax.plot([3.48, 3.72], [1.42, 1.42], color='#607893', lw=1.3)
    for start, end in [((3.72, 2), (4.01, 2)), ((5.3, 1.62), (5.3, 1.22)),
                       ((6.6, 2), (7.25, 2)), ((6.6, .84), (7.25, .84))]:
        ax.annotate('', xy=end, xytext=start, arrowprops=dict(arrowstyle='->', color='#607893', lw=1.4))
    return fig


def pool_figure(summary):
    """Show counts on a common color scale for the two pools of each benchmark."""
    fig, axes = plt.subplots(1, 3, figsize=(9, 4.9), sharey=True)
    fig.subplots_adjust(left=.11, right=.98, bottom=.09, top=.78, wspace=.16)
    for ax, name, original in zip(axes, DATASETS.values(), ('10 tools', '10 tools', '2–8 tools')):
        values = [[summary[name, pool, m]['correct'] for pool in POOLS] for m in RULES]
        ax.imshow(values, cmap='Blues', vmin=0, vmax=50, aspect='auto', interpolation='nearest')
        ax.set_title(name, weight='bold', pad=9)
        ax.set_xticks([0, 1], [original, '40 tools'])
        ax.set_yticks(range(len(RULES)), list(RULES))
        ax.xaxis.tick_top()
        ax.tick_params(length=0, pad=5)
        ax.spines[:].set_visible(False)
        for i, pair in enumerate(values):
            for j, count in enumerate(pair):
                color = 'white' if count >= 32 else '#102749'
                ax.text(j, i, str(count), color=color, ha='center', va='center', weight='bold')
            ax.axhline(i + .5, color='white', lw=1.2)
        ax.axvline(.5, color='white', lw=1.5)
    fig.suptitle('Correct selections out of 50 responses', weight='bold', fontsize=15)
    fig.text(.55, .025, 'Each pair uses the same 10 questions and 5 models.', ha='center')
    return fig


def cutoff_figure(cases):
    """Count the tools shown by Ours on each expanded pool."""
    fig, axes = plt.subplots(1, 3, figsize=(9, 3.35), sharey=True)
    fig.subplots_adjust(left=.08, right=.98, bottom=.20, top=.68, wspace=.14)
    for ax, name in zip(axes, DATASETS.values()):
        rows = [r for r in cases if r['dataset'] == name and r['pool'] == 'expanded'
                and r['method'] == 'Ours']
        counts = Counter((r['size'], bool(r['fallback'])) for r in rows)
        sizes = range(1, 9)
        gap = [counts[k, False] for k in sizes]
        fallback = [counts[k, True] for k in sizes]
        ax.bar(sizes, gap, color=COLORS[0], label='Cut at the largest gap')
        ax.bar(sizes, fallback, bottom=gap, color='#cf752f', label='Fallback to top 5')
        ax.set_title(name, weight='bold', fontsize=11)
        ax.set_xticks(sizes)
        ax.set_yticks(range(0, 11, 2))
        ax.spines[['right', 'top', 'left']].set_visible(False)
        ax.tick_params(length=0, pad=5)
        ax.set_axisbelow(True)
        ax.grid(axis='y', alpha=.2)
        for k, a, b in zip(sizes, gap, fallback):
            if a + b:
                ax.text(k, a + b + .25, str(a + b), ha='center', weight='bold')
    axes[0].set_ylabel('Questions out of 10')
    fig.suptitle('How many of the 40 tools did Ours retain?', weight='bold', fontsize=14)
    fig.legend(*axes[0].get_legend_handles_labels(), loc='upper center', ncol=2,
               bbox_to_anchor=(.5, .89), frameon=False)
    fig.text(.53, .035, 'Tools shown per question', ha='center')
    return fig


def main(out=ROOT / 'output' / 'analysis'):
    """Write separate audit tables and English charts for the report."""
    cases = []
    for n, name in DATASETS.items():
        cases.extend(compare(read(ROOT / 'results' / f'exp{n}-result.csv'), name))
    summary = summarize(cases)
    out.mkdir(parents=True, exist_ok=True)
    for name, rows in [('cases', cases), ('pools', list(summary.values())),
                       ('refusals', refusals()), ('sessions', sessions())]:
        write_csv(out / f'{name}.csv', rows[0].keys(), rows)
    plt.rcParams['svg.hashsalt'] = 'exp345'
    for name, fig in [('plot2-comparison', simple_figure()), ('selection', selection_figure()),
                      ('plot345-pools', pool_figure(summary)),
                      ('plot345-cutoff', cutoff_figure(cases))]:
        fig.savefig(out / f'{name}.svg', metadata={'Date': None})
        plt.close(fig)
    print(out)


if __name__ == '__main__':
    main()
