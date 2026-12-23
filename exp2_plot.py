# SPDX-License-Identifier: MIT AND LicenseRef-MITNC-1.0 AND LicenseRef-Team66-Reservation
# Copyright (c) 2026 CUHK AIMS5701 Team66 (2026-Term1)
"""Plot overall accuracy and mean input tokens for experiment 2."""

import csv
from pathlib import Path
from statistics import mean

import matplotlib.pyplot as plt
from matplotlib.ticker import PercentFormatter

from utils import retrieval
from utils.accuracy_plot import (draw_efficiency_panel, efficiency_legend_handles,
                                 set_efficiency_limits)
from utils.plot_style import COLORS, number, reciprocal_scale


ROOT = Path(__file__).resolve().parent
RULES = retrieval.RULES
DESCRIPTIONS = {'D0': 'Summary', 'D1': 'Summary + Distinction',
                'D2': 'Summary + Distinction + Boundary'}


def prepare(rows):
    """Read one complete overall row per method and description."""
    data = {}
    for row in rows:
        if row['split'] != 'overall':
            continue
        key = (row['method'], row['variant'])
        accuracy = number(row, 'accuracy')
        tokens = number(row, 'mean_prompt_tokens')
        if (key in data or row['n'] != '300' or row['prompt_tokens_count'] != row['n']
                or accuracy is None or accuracy > 1 or tokens is None):
            raise ValueError('Invalid or duplicate summary row: {}'.format(key))
        data[key] = {'accuracy': accuracy, 'mean_prompt_tokens': tokens}
    if set(data) != {(method, variant) for method in RULES for variant in DESCRIPTIONS}:
        raise ValueError('Expected all 30 experiment 2 conditions')
    return data


def make_figure(data, metric, label, reciprocal=False):
    """Use a shared scale and show the mean across methods in each panel."""
    fig, axes = plt.subplots(1, 3, sharey=True, figsize=(18, 8 if reciprocal else 5))
    accuracy = metric == 'accuracy'
    fmt = '{:.1%}' if accuracy else '{:,.1f}'
    all_values = [row[metric] for row in data.values() if row[metric] is not None]
    upper = 1.15 if accuracy else max(all_values) * 1.18
    if reciprocal:
        forward, inverse, c = reciprocal_scale(all_values)
        upper = max(all_values) * 1.15
        for ax in axes:
            ax.set_yscale('function', functions=(forward, inverse))
        axes[0].set_yticks([0, 50, 100, 150, 250, 500, 1000, 2000])
    for ax, (variant, description) in zip(axes, DESCRIPTIONS.items()):
        values = [data[method, variant][metric] for method in RULES]
        ax.bar(range(len(values)), values, width=1, color=COLORS)
        average = mean(values)
        ax.axhline(average, color='#111827', linewidth=1.5, label='Mean ' + fmt.format(average))
        if reciprocal:
            lowest = min(values)
            ax.axhline(lowest, color='#6b7280', linestyle='--', linewidth=1.2,
                       label='Lowest ' + fmt.format(lowest))
        ax.legend(loc='upper right', frameon=False, fontsize=9)
        ax.set_title(description, fontsize=11)
        ax.set_xticks(range(len(values)))
        ax.set_xticklabels([name + '\n' + fmt.format(v) for name, v in zip(RULES, values)], fontsize=9)
        ax.set_xlim(-0.7, len(values) - 0.3)
        ax.set_ylim(0, upper)
        ax.grid(axis='y', alpha=0.2)
        ax.set_axisbelow(True)
    if accuracy:
        axes[0].yaxis.set_major_formatter(PercentFormatter(1))
    ylabel = label + ('\n(reciprocal nonlinear scale)' if reciprocal else '')
    axes[0].set_ylabel(ylabel)
    fig.suptitle('Simple-Test: ' + label + (' (nonlinear y-axis)' if reciprocal else ''))
    if reciprocal:
        fig.text(0.5, 0.012,
                 'Nonlinear reciprocal y-axis y/(y+c), c={:.1f}; low values expanded, high values compressed.'.format(c),
                 ha='center', fontsize=8)
        fig.tight_layout(rect=(0, .05, 1, .96))
    else:
        fig.tight_layout(rect=(0, .03, 1, .96))
    return fig


def make_efficiency_figure(data, exclude_b0=False):
    """Plot token consumption against error so lower-left is better."""
    point_sets = []
    for variant in DESCRIPTIONS:
        point_sets.append({method: (data[method, variant]['mean_prompt_tokens'],
                                    data[method, variant]['accuracy'])
                           for method in RULES})
    fig, axes = plt.subplots(1, 3, sharex=True, sharey=True, figsize=(18, 6.5))
    include_b0 = not exclude_b0
    for ax, (variant, description), points in zip(axes, DESCRIPTIONS.items(), point_sets):
        draw_efficiency_panel(ax, points, description, include_b0=include_b0)
        ax.set_xlabel('Token consumption (lower is better)', fontsize=9)
    set_efficiency_limits(axes, point_sets, exclude_b0=exclude_b0)
    axes[0].set_ylabel('Accuracy (y ticks show accuracy; error = 1 - accuracy)')
    fig.legend(handles=efficiency_legend_handles(include_b0), loc='upper center',
               ncol=6, frameon=False, fontsize=8, bbox_to_anchor=(0.5, 0.92))
    title_suffix = ' (B0 excluded, zoomed axes)' if exclude_b0 else ''
    fig.suptitle('Simple-Test: Efficiency (lower-left is better)' + title_suffix)
    note = ('Lower-left is better: lower Token consumption and lower error (higher accuracy). '
            'Circle = Top 3, square = Top 5.')
    if exclude_b0:
        note = ('B0 is omitted for readability; axes are fitted to the remaining points '
                'with extra margin. ' + note)
    fig.text(0.5, 0.012, note, ha='center', fontsize=8)
    fig.tight_layout(rect=(0, .05, 1, .88))
    return fig


def main(out=ROOT / 'output' / 'charts'):
    """Regenerate accuracy, token, reciprocal-token and efficiency SVGs."""
    with (ROOT / 'results' / 'exp2-summary.csv').open(encoding='utf-8-sig', newline='') as stream:
        data = prepare(csv.DictReader(stream))
    out.mkdir(parents=True, exist_ok=True)
    plt.rcParams['svg.hashsalt'] = 'exp2'
    specs = [
        ('plot2-1.svg', 'accuracy', 'Accuracy', False),
        ('plot2-2.svg', 'mean_prompt_tokens', 'Mean Input Tokens per Request', False),
        ('plot2-2_reciprocal.svg', 'mean_prompt_tokens', 'Mean Input Tokens per Request', True),
    ]
    for filename, metric, label, reciprocal in specs:
        fig = make_figure(data, metric, label, reciprocal)
        fig.savefig(out / filename, metadata={'Date': None})
        plt.close(fig)
        print(out / filename)
    for filename, exclude_b0 in [('plot2-3.svg', False), ('plot2-3_noB0_zoom.svg', True)]:
        fig = make_efficiency_figure(data, exclude_b0)
        fig.savefig(out / filename, metadata={'Date': None})
        plt.close(fig)
        print(out / filename)


if __name__ == '__main__':
    main()
