# SPDX-License-Identifier: MIT AND LicenseRef-MITNC-1.0 AND LicenseRef-Team66-Reservation
# Copyright (c) 2026 CUHK AIMS5701 Team66 (2026-Term1)
"""Plot Exp6 Multi-Tool Selection with the shared external-benchmark layout."""
import csv
from pathlib import Path

import matplotlib.pyplot as plt

from utils import accuracy_plot as plot, api, retrieval


ROOT = Path(__file__).resolve().parent
RESULT = ROOT / 'results' / 'exp6-result.csv'
SUMMARY = ROOT / 'results' / 'exp6-summary.csv'
POOL = 'iterative'
TITLE = 'Exp6 Multi-Tool Selection'
POOL_LABEL = 'Iterative Search'


def read_data(result_path, summary_path):
    """Validate archived Exp6 CSVs and compute per-model/method chart values."""
    models = list(api.MODELS)
    methods = list(retrieval.RULES)
    planned = len(models) * len(methods) * 8
    with Path(result_path).open(encoding='utf-8-sig', newline='') as stream:
        rows = list(csv.DictReader(stream))
    with Path(summary_path).open(encoding='utf-8-sig', newline='') as stream:
        summary_rows = list(csv.DictReader(stream))
    if len(rows) != planned or len(summary_rows) != len(models) * len(methods):
        raise ValueError('Expected a complete Exp6 result and summary')
    summary = {(row['model'], row['method']): row for row in summary_rows}
    if len(summary) != len(models) * len(methods):
        raise ValueError('Duplicate Exp6 summary group')
    data = {}
    for model in models:
        for method in methods:
            subset = [row for row in rows if row['model'] == model and row['method'] == method]
            valid = [row for row in subset if row['score'] != '']
            if len(subset) != 8 or not valid:
                raise ValueError('Invalid Exp6 group: {} / {}'.format(model, method))
            score = sum(float(row['score']) for row in valid) / len(valid)
            tokens = sum(float(row['input_tokens']) for row in valid) / len(valid)
            saved = summary.get((model, method))
            if (saved is None or int(saved['valid']) != len(valid)
                    or abs(float(saved['mean_score']) - score) > 1e-9
                    or int(saved['planned']) != len(subset)):
                raise ValueError('Summary mismatch: {} / {}'.format(model, method))
            data[POOL, model, method] = {
                'accuracy': score, 'mean_prompt_tokens': tokens, 'n': len(valid)}
    return models, methods, data


def label_valid_counts(fig, models, methods, data):
    """Show how many valid sessions each method contributes to the mean."""
    for ax, model in zip(fig.axes, models):
        counts = sorted({data[POOL, model, method]['n'] for method in methods})
        shown = str(counts[0]) if len(counts) == 1 else '{}-{}'.format(counts[0], counts[-1])
        ax.set_title(f'{model} (valid n={shown} of 8 per method)', fontsize=10)


def main(result_path=RESULT, summary_path=SUMMARY, out=ROOT / 'output' / 'charts'):
    """Write score, input-token and efficiency charts in the Exp3-5 style."""
    models, methods, data = read_data(result_path, summary_path)
    print('Source:', result_path)
    out = Path(out)
    out.mkdir(parents=True, exist_ok=True)
    plt.rcParams['svg.hashsalt'] = 'exp6'
    specs = [
        ('plot6-1.svg', 'accuracy', 'Mean Normalized Score (valid sessions)', False),
        ('plot6-2.svg', 'mean_prompt_tokens', 'Mean Input Tokens per Valid Session', False),
        ('plot6-2_reciprocal.svg', 'mean_prompt_tokens',
         'Mean Input Tokens per Valid Session', True),
    ]
    for filename, metric, label, reciprocal in specs:
        fig = plot.make_combined_figure(models, methods, data, POOL, metric, TITLE,
                                        POOL_LABEL, reciprocal, metric_label=label)
        label_valid_counts(fig, models, methods, data)
        try:
            fig.savefig(out / filename, metadata={'Date': None})
        finally:
            plt.close(fig)
        print(out / filename)
    for filename, exclude_b0 in [('plot6-3.svg', False), ('plot6-3_noB0_zoom.svg', True)]:
        fig = plot.make_external_efficiency_figure(
            models, methods, data, POOL, TITLE, POOL_LABEL, exclude_b0,
            metric_label='Normalized Score')
        try:
            fig.savefig(out / filename, metadata={'Date': None})
        finally:
            plt.close(fig)
        print(out / filename)


if __name__ == '__main__':
    main()
