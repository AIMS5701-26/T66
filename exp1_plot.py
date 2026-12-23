# SPDX-License-Identifier: MIT AND LicenseRef-MITNC-1.0 AND LicenseRef-Team66-Reservation
# Copyright (c) 2026 CUHK AIMS5701 Team66 (2026-Term1)
"""Plot paired tool-name result CSV rows offline with matplotlib."""

import csv
from pathlib import Path

from utils.plot_style import COLORS, number


PAPERS = ('A', 'B', 'C', 'D')
CONDITIONS = ('WithRealName', 'WithoutRealName')
FIELDS = ('model', 'paper', 'case_id', 'condition', 'correct', 'completion_tokens')


def csv_path(text):
    """Return a validated absolute path to an existing result CSV."""
    text = str(text).strip()
    if len(text) >= 2 and text[0] == text[-1] and text[0] in "\"'":
        text = text[1:-1]
    if not text:
        raise ValueError('Enter the absolute path to a result CSV file.')
    path = Path(text).expanduser()
    if not path.is_absolute():
        raise ValueError('The result CSV path must be absolute.')
    if not path.is_file():
        raise ValueError('Result CSV does not exist: {}'.format(path))
    return path


def correct_value(value):
    """Read a boolean correctness flag, or None when invalid."""
    if isinstance(value, bool):
        return int(value)
    if type(value) is int and value in (0, 1):
        return value
    if isinstance(value, str):
        text = value.strip().casefold()
        if text in ('true', 'false'):
            return int(text == 'true')
        if text in ('1', '0'):
            return int(text == '1')
    return None


def prepare(rows):
    """Aggregate complete case groups by model, condition, and paper."""
    groups = {}
    seen = set()
    for row in rows:
        model = str(row.get('model') or '').strip()
        paper = str(row.get('paper') or '').strip()
        condition = str(row.get('condition') or '').strip()
        if not model or paper not in PAPERS or condition not in CONDITIONS:
            continue
        case_id = str(row.get('case_id') or '').strip()
        if not case_id:
            raise ValueError('Missing case ID: {} / {} / {}'.format(model, paper, condition))
        key = (model, paper, condition, case_id)
        if key in seen:
            raise ValueError('Duplicate case row: {} / {} / {} / {}'.format(*key))
        seen.add(key)
        groups.setdefault((model, paper, condition), []).append(
            (correct_value(row.get('correct')), number(row, 'completion_tokens')))
    if not groups:
        raise ValueError('No recognized paper rows found.')

    data = {}
    for model, paper, condition in groups:
        data.setdefault(model, {c: {} for c in CONDITIONS})
    for (model, paper, condition), items in groups.items():
        complete = len(items) == 5
        correct = [value for value, _ in items]
        tokens = [value for _, value in items]
        accuracy = (sum(correct) / len(correct)
                    if complete and all(value is not None for value in correct) else None)
        total = (sum(tokens)
                 if complete and all(value is not None for value in tokens) else None)
        data[model][condition][paper] = {'accuracy': accuracy, 'tokens': total}
    return data


def group_mean(group, metric):
    """Return a mean only when all four paper values are available."""
    values = [group.get(p, {}).get(metric) for p in PAPERS]
    return sum(values) / len(values) if all(v is not None for v in values) else None


def make_figure(data, metric):
    """Create one shared-axis grouped bar subplot per model."""
    import matplotlib.pyplot as plt
    from matplotlib.ticker import PercentFormatter

    models = sorted(data)
    fig, axes = plt.subplots(1, len(models), sharey=True, squeeze=False,
                             figsize=(max(6, 5 * len(models)), 5))
    axes = list(axes[0])
    values = [group.get(p, {}).get(metric) for model in data.values()
              for group in model.values() for p in PAPERS]
    upper = max([v for v in values if v is not None] or [0])
    upper = max(1.15, upper * 1.18) if metric == 'accuracy' else max(1, upper * 1.18)
    for ax, model in zip(axes, models):
        for group_index, condition in enumerate(CONDITIONS):
            start = group_index * 5
            group = data[model][condition]
            for i, paper in enumerate(PAPERS):
                value = group.get(paper, {}).get(metric)
                if value is None:
                    ax.text(start + i, upper * 0.02, 'N/A', ha='center', va='bottom', fontsize=8, rotation=90)
                else:
                    ax.bar(start + i, value, width=1, color=COLORS[i])
            mean = group_mean(group, metric)
            if mean is not None:
                ax.plot([start - 0.5, start + 3.5], [mean, mean], color='#111827', linewidth=1.5)
                label = '{:.1%}'.format(mean) if metric == 'accuracy' else '{:,.1f}'.format(mean)
                ax.annotate('Mean ' + label, (start + 1.5, mean), xytext=(0, 5),
                            textcoords='offset points', ha='center', fontsize=8)
            else:
                ax.text(start + 1.5, 0.98, 'Mean N/A', transform=ax.get_xaxis_transform(),
                        ha='center', va='top', fontsize=8)
            ax.text(start + 1.5, -0.14, condition, transform=ax.get_xaxis_transform(),
                    ha='center', va='top', fontsize=9)
        ax.set_title(model, fontsize=10)
        ax.set_xticks([0, 1, 2, 3, 5, 6, 7, 8])
        ax.set_xticklabels(PAPERS * 2)
        ax.set_xlim(-0.7, 8.7)
        ax.set_ylim(0, upper)
        ax.grid(axis='y', alpha=0.2)
        ax.set_axisbelow(True)
        if metric == 'accuracy':
            ax.yaxis.set_major_formatter(PercentFormatter(1))
    axes[0].set_ylabel('Accuracy' if metric == 'accuracy' else 'Output tokens per Question Set')
    fig.suptitle('Accuracy by Question Set' if metric == 'accuracy' else 'Output tokens by Question Set')
    fig.tight_layout(rect=(0, .06, 1, .94))
    return fig, axes


def generate(path):
    """Read one result CSV and update the two SVG charts in output/charts."""
    path = csv_path(str(path))
    with path.open(encoding='utf-8-sig', newline='') as stream:
        reader = csv.DictReader(stream)
        fields = reader.fieldnames or []
        if len(fields) != len(set(fields)) or not set(FIELDS) <= set(fields):
            raise ValueError('Invalid CSV header: {}'.format(path))
        data = prepare(reader)
    import matplotlib.pyplot as plt

    out = Path(__file__).resolve().parent / 'output' / 'charts'
    out.mkdir(parents=True, exist_ok=True)
    charts = [('plot1-1.svg', 'accuracy'), ('plot1-2.svg', 'tokens')]
    files = []
    for filename, metric in charts:
        fig, _ = make_figure(data, metric)
        try:
            target = out / filename
            fig.savefig(target, format='svg')
            files.append(target)
        finally:
            plt.close(fig)
    return files


def main():
    """Prompt for a result CSV path and print generated chart paths."""
    try:
        path = csv_path(input('Paste the absolute path to the result CSV: '))
        for file in generate(path):
            print(file)
    except ImportError:
        raise SystemExit('Matplotlib is required for plotting; install it in your Python environment.')
    except (OSError, ValueError, KeyError, csv.Error) as error:
        raise SystemExit('Could not create charts: {}'.format(error))


if __name__ == '__main__':
    main()
