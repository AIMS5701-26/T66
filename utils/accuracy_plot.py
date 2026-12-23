# SPDX-License-Identifier: MIT AND LicenseRef-MITNC-1.0 AND LicenseRef-Team66-Reservation
# Copyright (c) 2026 CUHK AIMS5701 Team66 (2026-Term1)
"""Plot paired candidate pools for the external benchmarks."""
import csv
import json
from pathlib import Path
from statistics import mean

import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.ticker import FuncFormatter, PercentFormatter

from utils import api, retrieval
from utils.plot_style import COLORS, number, reciprocal_scale


EFFICIENCY_GROUPS = (('B1', '#2563eb'), ('B2', '#ea580c'),
                     ('B3', '#16a34a'), ('B4', '#9333ea'))


ROOT = Path(__file__).resolve().parents[1]


def read_summary(path, pools=(10, 40)):
    """Validate the summary against its experiment's planned conditions."""
    with (path.parent / 'config.json').open(encoding='utf-8') as stream:
        config = json.load(stream)
    models, methods, n = config['models'], list(config['methods']), config['limit']
    if (not isinstance(n, int) or n < 1 or list(models) != list(api.MODELS)
            or methods != list(retrieval.RULES)):
        raise ValueError('Expected five Exp1 models and all ten methods')
    if config.get('pool_sizes') != list(pools):
        raise ValueError('Unexpected candidate pools')
    expected = {(pool, model, method) for pool in pools for model in models for method in methods}
    if len(expected) != 2 * len(models) * len(methods):
        raise ValueError('Duplicate experiment conditions')
    data = {}
    with path.open(encoding='utf-8-sig', newline='') as stream:
        for row in csv.DictReader(stream):
            pool = row['pool_size']
            key = ('native' if pool == 'native' else int(pool), row['model'], row['method'])
            accuracy = number(row, 'accuracy')
            tokens = number(row, 'mean_prompt_tokens')
            correct = number(row, 'correct')
            if (key not in expected or key in data or row['n'] != str(n)
                    or row['prompt_tokens_count'] != str(n) or accuracy is None
                    or accuracy > 1 or tokens is None or correct is None
                    or correct > n or not correct.is_integer()
                    or abs(accuracy - correct / n) > 1e-9):
                raise ValueError('Invalid summary row: {}'.format(key))
            data[key] = {'accuracy': accuracy, 'mean_prompt_tokens': tokens, 'n': n}
    if set(data) != expected:
        raise ValueError('Missing experiment conditions')
    return models, methods, data


def latest_summary(number=3, pools=(10, 40)):
    """Find the newest valid, complete summary by directory name."""
    for path in sorted((ROOT / 'output').glob(f'exp{number}-*/summary.csv'), reverse=True):
        try:
            return path, read_summary(path, pools)
        except (OSError, ValueError, KeyError, TypeError, csv.Error) as error:
            print('Skipping {}: {}'.format(path, error))
    raise ValueError(f'No complete experiment {number} summary found')


def make_figure(model, methods, data, pools, labels, title):
    """Create one accuracy-only figure for one model, one panel per pool."""
    fig, axes = plt.subplots(1, len(pools), sharey=True, figsize=(15, 5))
    for ax, pool, label in zip(axes, pools, labels):
        rows = [data[pool, model, method] for method in methods]
        values = [row['accuracy'] for row in rows]
        ax.bar(methods, values, width=1, color=COLORS)
        average = mean(values)
        ax.axhline(average, color='#111827',
                   label='Mean across methods ' + f'{average:.1%}')
        ax.legend(loc='upper right', frameon=False, fontsize=9)
        ax.set_title(f"{label} (n={rows[0]['n']} per method)", fontsize=10)
        ax.set_xticks(range(len(methods)))
        ax.set_xticklabels([m + '\n' + f'{v:.1%}' for m, v in zip(methods, values)], fontsize=9)
        ax.set_ylim(0, 1.15)
        ax.set_ylabel('Accuracy')
        ax.grid(axis='y', alpha=0.2)
        ax.set_axisbelow(True)
    axes[0].yaxis.set_major_formatter(PercentFormatter(1))
    fig.suptitle(f'{title} — {model}')
    fig.tight_layout(rect=(0, .03, 1, .96))
    return fig


def read_archive_summary(path, pools=(10, 40)):
    """Validate an archived summary without a neighboring run config."""
    models = list(api.MODELS)
    methods = list(retrieval.RULES)
    expected = {(pool, model, method) for pool in pools for model in models for method in methods}
    data = {}
    counts = set()
    with path.open(encoding='utf-8-sig', newline='') as stream:
        for row in csv.DictReader(stream):
            pool = row['pool_size']
            key = ('native' if pool == 'native' else int(pool), row['model'], row['method'])
            n = number(row, 'n')
            accuracy = number(row, 'accuracy')
            tokens = number(row, 'mean_prompt_tokens')
            correct = number(row, 'correct')
            if (key not in expected or key in data or n is None or n < 1
                    or n != int(n) or row['prompt_tokens_count'] != row['n']
                    or accuracy is None or accuracy > 1 or tokens is None
                    or correct is None or correct > n or not correct.is_integer()
                    or abs(accuracy - correct / n) > 1e-9):
                raise ValueError('Invalid archived summary row: {}'.format(key))
            counts.add(int(n))
            data[key] = {'accuracy': accuracy, 'mean_prompt_tokens': tokens, 'n': int(n)}
    if len(counts) != 1 or set(data) != expected:
        raise ValueError('Incomplete archived summary')
    return models, methods, data


def make_combined_figure(models, methods, data, pool, metric, title, pool_label,
                         reciprocal=False, metric_label=None):
    """Create one horizontal panel per model, with baselines grouped in each panel."""
    accuracy = metric == 'accuracy'
    fmt = '{:.1%}' if accuracy else '{:,.1f}'
    if accuracy:
        upper, ylabel = 1.15, metric_label or 'Accuracy'
    else:
        vals = [row[metric] for key, row in data.items() if key[0] == pool]
        upper = max(vals) * (1.15 if reciprocal else 1.18) if vals else 1
        ylabel = metric_label or 'Mean Input Tokens per Request'
    fig, axes = plt.subplots(1, len(models), sharey=True, squeeze=False,
                             figsize=(max(6, 5.2 * len(models)), 8 if reciprocal else 5))
    if reciprocal:
        forward, inverse, c = reciprocal_scale(vals)
        for ax in axes[0]:
            ax.set_yscale('function', functions=(forward, inverse))
    for ax, model in zip(axes[0], models):
        rows = [data[pool, model, method] for method in methods]
        values = [row[metric] for row in rows]
        ax.bar(methods, values, width=1, color=COLORS)
        average = mean(values)
        ax.axhline(average, color='#111827', linewidth=1.5,
                   label='Mean across methods ' + fmt.format(average))
        if reciprocal:
            lowest = min(values)
            ax.axhline(lowest, color='#6b7280', linestyle='--', linewidth=1.2,
                       label='Lowest ' + fmt.format(lowest))
        ax.legend(loc='upper right', frameon=False, fontsize=8)
        ax.set_title(f"{model} (n={rows[0]['n']} per method)", fontsize=10)
        ax.set_xticks(range(len(methods)))
        ax.set_xticklabels([m + '\n' + fmt.format(v) for m, v in zip(methods, values)],
                           fontsize=8)
        ax.set_ylim(0, upper)
        ax.grid(axis='y', alpha=0.2)
        ax.set_axisbelow(True)
    axes[0][0].set_ylabel(ylabel + ('\n(reciprocal nonlinear scale)' if reciprocal else ''))
    if accuracy:
        axes[0][0].yaxis.set_major_formatter(PercentFormatter(1))
    fig.suptitle(f'{title}: {pool_label} — {ylabel}' +
                 (' (nonlinear y-axis)' if reciprocal else ''))
    if reciprocal:
        fig.text(0.5, 0.012,
                 'Nonlinear reciprocal y-axis y/(y+c), c={:.1f}; low values expanded, high values compressed.'.format(c),
                 ha='center', fontsize=8)
        fig.tight_layout(rect=(0, .05, 1, .95))
    else:
        fig.tight_layout(rect=(0, .03, 1, .95))
    return fig


def draw_efficiency_panel(ax, points, panel_title, include_b0=True):
    """Draw one lower-left-is-better token/error panel for method points."""
    for family, color in EFFICIENCY_GROUPS:
        low = f'{family}-3'
        high = f'{family}-5'
        if low in points and high in points:
            x1, y1 = points[low][0], 1 - points[low][1]
            x2, y2 = points[high][0], 1 - points[high][1]
            ax.plot([x1, x2], [y1, y2], color=color, linewidth=1.5, zorder=2)
            ax.scatter([x1], [y1], color=color, marker='o', s=42, zorder=3)
            ax.scatter([x2], [y2], color=color, marker='s', s=42, zorder=3)
    if include_b0 and 'B0' in points:
        x, y = points['B0'][0], 1 - points['B0'][1]
        ax.scatter([x], [y], color='#111827', marker='D', s=52, zorder=4)
        ax.annotate('B0', (x, y), xytext=(4, 4), textcoords='offset points', fontsize=7)
    if 'Ours' in points:
        x, y = points['Ours'][0], 1 - points['Ours'][1]
        ax.scatter([x], [y], color='#dc2626', marker='*', s=95, zorder=5)
        ax.annotate('Ours', (x, y), xytext=(4, -10), textcoords='offset points', fontsize=7)
    ax.set_title(panel_title, fontsize=10)
    ax.grid(alpha=0.2)
    ax.set_axisbelow(True)
    ax.xaxis.set_major_formatter(FuncFormatter(lambda value, _: '{:,.0f}'.format(value)))
    ax.yaxis.set_major_formatter(FuncFormatter(lambda value, _: '{:.0%}'.format(1.0 - value)))


def efficiency_legend_handles(include_b0=True):
    """Return shared legend handles for baseline lines and standalone methods."""
    handles = [Line2D([0], [0], color=color, marker='o', linewidth=1.5,
                      markerfacecolor='white', markeredgecolor=color,
                      label=f'{family} Top3→Top5')
               for family, color in EFFICIENCY_GROUPS]
    if include_b0:
        handles.append(Line2D([0], [0], color='#111827', marker='D',
                              linestyle='None', label='B0'))
    handles.append(Line2D([0], [0], color='#dc2626', marker='*',
                          linestyle='None', label='Ours'))
    return handles


def set_efficiency_limits(axes, point_sets, exclude_b0=False):
    """Use shared lower-left-better linear limits, optionally zoomed without B0."""
    tokens, errors = [], []
    for points in point_sets:
        for method, (token, accuracy) in points.items():
            if exclude_b0 and method == 'B0':
                continue
            tokens.append(token)
            errors.append(1 - accuracy)
    if tokens:
        xmin, xmax = min(tokens), max(tokens)
        ymin, ymax = min(errors), max(errors)
        if exclude_b0:
            xpad = (xmax - xmin) * 0.10 or max(xmax * 0.08, 0.1)
            ypad = (ymax - ymin) * 0.12 or max(ymax * 0.04, 0.02)
            xmin, xmax = xmin - xpad, xmax + xpad
            ymin, ymax = ymin - ypad, ymax + ypad
        else:
            xmin, xmax = -max(xmax * 0.03, 1), max(xmax * 1.10, 1)
            ymin, ymax = -max(ymax * 0.08, 0.005), max(ymax * 1.12, 0.05)
    else:
        xmin, xmax, ymin, ymax = 0, 1, 0, 1
    for ax in axes:
        ax.set_xlim(xmin, xmax)
        ax.set_ylim(ymin, ymax)


def make_external_efficiency_figure(models, methods, data, pool, title, pool_label,
                                    exclude_b0=False, metric_label='Accuracy'):
    """Create one lower-left-better efficiency figure with one panel per model."""
    point_sets = [
        {method: (data[pool, model, method]['mean_prompt_tokens'],
                  data[pool, model, method]['accuracy'])
         for method in methods}
        for model in models
    ]
    fig, axes = plt.subplots(1, len(models), sharex=True, sharey=True,
                             squeeze=False, figsize=(max(6, 5.2 * len(models)), 6.5))
    include_b0 = not exclude_b0
    for ax, model, points in zip(axes[0], models, point_sets):
        draw_efficiency_panel(ax, points, model, include_b0=include_b0)
        ax.set_xlabel('Token consumption (lower is better)', fontsize=9)
    set_efficiency_limits(axes[0], point_sets, exclude_b0=exclude_b0)
    name = metric_label.lower()
    axes[0][0].set_ylabel(f'{metric_label} (y ticks show {name}; error = 1 - {name})')
    fig.legend(handles=efficiency_legend_handles(include_b0), loc='upper center',
               ncol=6, frameon=False, fontsize=8, bbox_to_anchor=(0.5, 0.92))
    title_suffix = ' (B0 excluded, zoomed axes)' if exclude_b0 else ''
    fig.suptitle(f'{title}: {pool_label} — Efficiency (lower-left is better)' + title_suffix)
    note = (f'Lower-left is better: lower Token consumption and lower error (higher {name}). '
            'Circle = Top 3, square = Top 5.')
    if exclude_b0:
        note = ('B0 is omitted for readability; axes are fitted to the remaining points '
                'with extra margin. ' + note)
    fig.text(0.5, 0.012, note, ha='center', fontsize=8)
    fig.tight_layout(rect=(0, .05, 1, .88))
    return fig


def main_efficiency(number=3, title='MetaTool Similar', first=10, label='Original 10-Tool Pool'):
    """Write full and B0-excluded zoomed efficiency figures for both pools."""
    pools = (first, 40)
    try:
        path, (models, methods, data) = latest_summary(number, pools)
    except ValueError:
        path = ROOT / 'results' / f'exp{number}-summary.csv'
        if not path.is_file():
            raise
        models, methods, data = read_archive_summary(path, pools)
    print('Source:', path)
    out = ROOT / 'output' / 'charts'
    out.mkdir(parents=True, exist_ok=True)
    plt.rcParams['svg.hashsalt'] = f'exp{number}'
    specs = [
        (f'plot{number}-5.svg', first, label, False),
        (f'plot{number}-6.svg', 40, 'Expanded 40-Tool Pool', False),
        (f'plot{number}-5_noB0_zoom.svg', first, label, True),
        (f'plot{number}-6_noB0_zoom.svg', 40, 'Expanded 40-Tool Pool', True),
    ]
    for filename, pool, pool_label, exclude_b0 in specs:
        fig = make_external_efficiency_figure(models, methods, data, pool, title,
                                              pool_label, exclude_b0)
        try:
            fig.savefig(out / filename, metadata={'Date': None})
        finally:
            plt.close(fig)
        print(out / filename)


def main(number=3, title='MetaTool Similar', first=10, label='Original 10-Tool Pool'):
    """Write one two-pool accuracy chart per model from the latest complete run."""
    pools = (first, 40)
    path, (models, methods, data) = latest_summary(number, pools)
    print('Source:', path)
    out = ROOT / 'output' / 'charts'
    out.mkdir(parents=True, exist_ok=True)
    plt.rcParams['svg.hashsalt'] = f'exp{number}'
    labels = (label, 'Expanded 40-Tool Pool')
    for model in models:
        filename = f"plot{number}-{model.split('/')[-1]}.svg"
        fig = make_figure(model, methods, data, pools, labels, title)
        try:
            fig.savefig(out / filename, metadata={'Date': None})
        finally:
            plt.close(fig)
        print(out / filename)


def main_combined(number=3, title='MetaTool Similar', first=10, label='Original 10-Tool Pool'):
    """Write four combined charts: accuracy/tokens for both candidate pools."""
    pools = (first, 40)
    try:
        path, (models, methods, data) = latest_summary(number, pools)
    except ValueError:
        path = ROOT / 'results' / f'exp{number}-summary.csv'
        if not path.is_file():
            raise
        models, methods, data = read_archive_summary(path, pools)
    print('Source:', path)
    out = ROOT / 'output' / 'charts'
    out.mkdir(parents=True, exist_ok=True)
    plt.rcParams['svg.hashsalt'] = f'exp{number}'
    specs = [
        (f'plot{number}-1.svg', first, 'accuracy', label, False),
        (f'plot{number}-2.svg', 40, 'accuracy', 'Expanded 40-Tool Pool', False),
        (f'plot{number}-3.svg', first, 'mean_prompt_tokens', label, False),
        (f'plot{number}-4.svg', 40, 'mean_prompt_tokens', 'Expanded 40-Tool Pool', False),
        (f'plot{number}-3_reciprocal.svg', first, 'mean_prompt_tokens', label, True),
        (f'plot{number}-4_reciprocal.svg', 40, 'mean_prompt_tokens', 'Expanded 40-Tool Pool', True),
    ]
    for filename, pool, metric, pool_label, reciprocal in specs:
        fig = make_combined_figure(models, methods, data, pool, metric, title,
                                   pool_label, reciprocal)
        try:
            fig.savefig(out / filename, metadata={'Date': None})
        finally:
            plt.close(fig)
        print(out / filename)
