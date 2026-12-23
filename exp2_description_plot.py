# SPDX-License-Identifier: MIT AND LicenseRef-MITNC-1.0 AND LicenseRef-Team66-Reservation
# Copyright (c) 2026 CUHK AIMS5701 Team66 (2026-Term1)
"""Compare tool descriptions by task type and inspect Qwen4 selection errors."""

import argparse
import csv
from statistics import mean

import matplotlib.pyplot as plt
from matplotlib.ticker import PercentFormatter

import exp2_plot
from exp2_plot import ROOT, RULES
from utils.api import MODELS
from utils.plot_style import COLORS, reciprocal_scale


QWEN = 'alibaba-cn/qwen4-35b-a3b'
DESCRIPTIONS = {'D0': '总结', 'D1': '总结+区别', 'D2': '总结+区别+边界'}
GROUPS = {'B0': '全量展示（B0）', 'Top-3': '前三', 'Top-5': '前五', 'Ours': '动态筛选（本文）'}
METHODS = {'B1': 'BM25', 'B2': '向量检索', 'B3': '排名融合', 'B4': '重排'}


def accuracy(rows):
    """Keep invalid responses in the denominator."""
    return mean(row['correct'] == 'True' for row in rows)


def prepare():
    """Split the archived responses using the original question labels."""
    with (ROOT / 'exp1&2_input_c.csv').open(encoding='utf-8-sig', newline='') as stream:
        solvable = {row['case_id']: row['gold'] != 'NONE' for row in csv.DictReader(stream)}
    with (ROOT / 'results' / 'exp2-result.csv').open(encoding='utf-8-sig', newline='') as stream:
        rows = list(csv.DictReader(stream))

    seen = set()
    groups = {variant: [] for variant in DESCRIPTIONS}
    for row in rows:
        method, variant, repeat = row['condition'].split('/')
        key = (row['model'], row['case_id'], row['condition'])
        if (key in seen or row['model'] not in MODELS or method not in RULES
                or repeat not in ('R1', 'R2', 'R3') or row['correct'] not in ('True', 'False')):
            raise ValueError('Invalid or duplicate result: {}'.format(key))
        seen.add(key)
        # Combine B1 to B4 at each fixed K, keeping the adaptive policy separate.
        rule = RULES[method][1]
        row['group'] = 'Top-{}'.format(rule['k']) if rule['kind'] == 'fixed' else method
        groups[variant].append(row)
    if len(rows) != 9000 or len(solvable) != 20 or sum(solvable.values()) != 16:
        raise ValueError('Expected 9,000 responses on 16 solvable and 4 no-tool questions')

    scores, errors, methods = [], [], []
    for variant, group in groups.items():
        yes = [r for r in group if solvable[r['case_id']]]
        no = [r for r in group if not solvable[r['case_id']]]
        scores.append([accuracy(yes), accuracy(group), accuracy(no)])

        invalid = [r for r in yes if r['outcome'] == 'invalid_output']
        qwen = sum(r['model'] == QWEN for r in invalid)
        wrong = sum(r['outcome'] == 'wrong_tool' for r in yes)
        total = sum(r['correct'] == 'False' for r in yes)
        if total != len(invalid) + wrong:
            raise ValueError('Unexpected error type on answerable questions')
        errors.append([qwen, len(invalid) - qwen, wrong, total])

        if variant == 'D2':
            for name in GROUPS:
                block = [r for r in yes if r['model'] == QWEN and r['group'] == name]
                tokens = mean(int(r['prompt_tokens']) for r in block)
                count = sum(r['outcome'] == 'invalid_output' for r in block)
                methods.append([name, tokens, accuracy(block), count, len(block)])
    return scores, errors, methods


def description_figure(scores, english=False):
    """Label each line directly so the plot can stand alone."""
    fig, ax = plt.subplots(figsize=(9, 5.2))
    names = ('有解题正确率', '综合正确率', '无解题正确拒选率')
    ticks = list(DESCRIPTIONS.values())
    if english:
        names = ('Correct selection', 'Overall accuracy', 'Correct abstention')
        ticks = ['Summary', 'Summary\n+ Distinction', 'Summary + Distinction\n+ Boundary']
    styles = [(COLORS[0], 'o', 10), ('#5b687c', 's', -17), ('#087c70', '^', -17)]
    for values, name, (color, marker, offset) in zip(zip(*scores), names, styles):
        ax.plot(range(3), values, color=color, marker=marker, linewidth=2.4, markersize=8)
        for x, value in enumerate(values):
            ax.annotate('{:.2%}'.format(value), (x, value), xytext=(0, offset),
                        textcoords='offset points', ha='center', color=color, fontsize=11,
                        bbox={'facecolor': 'white', 'edgecolor': 'none', 'pad': 0.5})
        ax.text(2.09, values[-1], name, color=color, va='center', weight='bold', fontsize=11)

    title = 'Accuracy by tool description' if english else '工具描述与正确率'
    ax.set_title(title, fontsize=15, weight='semibold', pad=12)
    ax.set_xticks(range(3), ticks)
    ax.set_xlim(-.18, 2.91)
    ax.set_ylim(.44, 1.05)
    ax.set_yticks([.5, .6, .7, .8, .9, 1])
    ax.yaxis.set_major_formatter(PercentFormatter(1, decimals=0))
    ax.tick_params(length=0, pad=8, labelsize=11)
    ax.spines[:].set_visible(False)
    ax.grid(axis='y', alpha=.25)
    fig.tight_layout()
    return fig


def write_tables(path, errors, methods):
    """Keep counts and denominators editable in the report."""
    labels = ('无效输出（Qwen4-35B-A3B）', '无效输出（其余四个模型）',
              '选错工具（全部五个模型）', '**错误总次数**')
    lines = [
        '![工具描述与正确率](plot2-4.svg)', '',
        '每种描述下，16 道有解题共获得 2,400 次回答，4 道无解题共获得 600 次回答。无效输出计为错误。', '',
        '**五个模型在有解题上的错误次数**', '',
        '| 错误类型 | ' + ' | '.join(DESCRIPTIONS.values()) + ' |', '|---|---:|---:|---:|']
    for label, counts in zip(labels, zip(*errors)):
        lines.append('| {} | {} | {} | {} |'.format(label, *counts))

    lines.extend(['', '**Qwen4-35B-A3B 在“总结+区别+边界”条件下的有解题表现**', '',
                  '| 筛选方法 | 平均输入词元数 | 正确率 | 无效输出次数 / 回答总次数 |',
                  '|---|---:|---:|---:|'])
    for name, tokens, rate, count, n in methods:
        lines.append('| {} | {:,.1f} | {:.2%} | {}/{} |'.format(GROUPS[name], tokens, rate, count, n))
    lines.extend(['', '前三和前五分别汇总 B1–B4 四种方法的结果。输入词元数按完整请求统计，包含提示、用户请求和候选列表。',
                  '', '**附录 C　各检索方法的结果**', '',
                  '![各检索方法的候选命中率与 Qwen4-35B-A3B 的工具选择正确率](plot2-5.svg)', ''])
    path.write_text('\n'.join(lines), encoding='utf-8')


def appendix_figure(english=False):
    """Show fixed-k results separately from the main comparison."""
    with (ROOT / 'results' / 'exp2-summary.csv').open(encoding='utf-8-sig', newline='') as stream:
        rows = {(r['method'], r['variant']): r for r in csv.DictReader(stream)
                if r['split'] == 'model' and r['value'] == QWEN}

    methods, descriptions = METHODS, DESCRIPTIONS
    title = '不同检索方法下 Qwen4-35B-A3B 的工具选择正确率'
    note = '命中率按 16 道有解题统计。每根柱子表示 48 次回答的正确率（16 道题，每题 3 轮）。'
    if english:
        methods = {'B1': 'BM25', 'B2': 'Dense retrieval', 'B3': 'Rank fusion', 'B4': 'Reranking'}
        descriptions = exp2_plot.DESCRIPTIONS
        title = 'Qwen4-35B-A3B selection accuracy by retrieval method'
        note = 'Hit@k covers 16 answerable questions. Each bar shows accuracy over 48 responses (16 questions × 3 runs).'
    fig, axes = plt.subplots(1, 2, figsize=(18, 5))
    colors = (COLORS[1], '#3b82d0', COLORS[0])
    for ax, k in zip(axes, (3, 5)):
        labels = []
        rates = {variant: [] for variant in DESCRIPTIONS}
        for code, name in methods.items():
            method = '{}-{}'.format(code, k)
            # Each question uses the same shortlist for all three runs and descriptions.
            hits = int(rows[method, 'D0']['hits'])
            for variant in DESCRIPTIONS:
                row = rows[method, variant]
                if row['solvable'] != '48' or int(row['hits']) != hits or hits % 3:
                    raise ValueError('Inconsistent retrieval counts for ' + method)
                rates[variant].append(int(row['correct_tool']) / 48)
            hit_label = f'命中率 {hits / 48:.0%}（{hits // 3}/16）'
            if english:
                hit_label = f'Hit@{k} = {hits / 48:.0%} ({hits // 3}/16)'
            labels.append(code + ' · ' + name + '\n' + hit_label)
        for i, (variant, values) in enumerate(rates.items()):
            x = [j + (i - 1) * .28 for j in range(len(labels))]
            bars = ax.bar(x, values, width=.26, color=colors[i], label=descriptions[variant])
            text = ['100%' if v == 1 else '{:.2%}'.format(v) for v in values]
            ax.bar_label(bars, labels=text, padding=3, fontsize=9)
        ax.set_title(('Top {} candidates' if english else '保留前 {} 个工具').format(k))
        ax.set_xticks(range(len(labels)), labels)
        ax.set_ylim(0, 1.13)
        ax.yaxis.set_major_formatter(PercentFormatter(1))
        ax.spines[['top', 'right']].set_visible(False)
        ax.grid(axis='y', alpha=.2)
        ax.set_axisbelow(True)
    axes[0].set_ylabel('Selection accuracy' if english else '有解题正确率')
    fig.suptitle(title, weight='semibold', fontsize=15)
    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(handles, labels, loc='upper center', ncol=3, frameon=False, bbox_to_anchor=(.5, .93))
    fig.text(.5, .02, note, ha='center')
    fig.tight_layout(rect=(0, .06, 1, .9))
    return fig


def overview_charts(out):
    """Reuse the original Exp2 plots and leave their English SVGs intact."""
    with (ROOT / 'results' / 'exp2-summary.csv').open(encoding='utf-8-sig', newline='') as stream:
        data = exp2_plot.prepare(csv.DictReader(stream))
    out.mkdir(parents=True, exist_ok=True)
    specs = [('plot2-1', 'accuracy', '正确率', False),
             ('plot2-2', 'mean_prompt_tokens', '每次请求的平均输入词元数', False),
             ('plot2-2_reciprocal', 'mean_prompt_tokens', '每次请求的平均输入词元数', True)]
    for name, metric, label, reciprocal in specs:
        fig = exp2_plot.make_figure(data, metric, label, reciprocal)
        fig.suptitle('单工具选择与拒选实验 · ' + label)
        fig.axes[0].set_ylabel(label + ('（非线性纵轴）' if reciprocal else ''))
        if reciprocal:
            _, _, c = reciprocal_scale([row[metric] for row in data.values()])
            fig.texts[-1].set_text('纵轴使用 y/(y+c)，c={:.1f}。低值区放大，高值区压缩。'.format(c))
        for ax, title in zip(fig.axes, DESCRIPTIONS.values()):
            ax.set_title(title)
            for text in ax.get_legend().get_texts():
                text.set_text(text.get_text().replace('Mean ', '平均值 ').replace('Lowest ', '最低值 '))
            ax.set_xticks(ax.get_xticks(), [t.get_text().replace('Ours', '动态筛选') for t in ax.get_xticklabels()])
        fig.savefig(out / (name + '.svg'), metadata={'Date': None})
        plt.close(fig)

    for zoom, name in [(False, 'plot2-3'), (True, 'plot2-3_noB0_zoom')]:
        fig = exp2_plot.make_efficiency_figure(data, exclude_b0=zoom)
        fig.suptitle('输入词元数与正确率' + ('（不含 B0，局部放大）' if zoom else ''))
        fig.texts[-1].set_text('越靠左下角，输入越短、正确率越高。圆点表示前三，方点表示前五。')
        fig.axes[0].set_ylabel('正确率（越往下越高）')
        for ax, title in zip(fig.axes, DESCRIPTIONS.values()):
            ax.set_title(title)
            ax.set_xlabel('平均输入词元数（越少越好）')
            for text in ax.texts:
                text.set_text(text.get_text().replace('Ours', '动态筛选'))
        for text in fig.legends[0].get_texts():
            text.set_text(text.get_text().replace('Top3→Top5', '前三→前五').replace('Ours', '动态筛选'))
        fig.savefig(out / (name + '.svg'), metadata={'Date': None})
        plt.close(fig)


def main(out=ROOT / 'output' / 'charts', english=False):
    """Generate the Chinese figures and tables, or a separate English figure set."""
    plt.rcParams['svg.hashsalt'] = 'exp2'
    if english:
        out = out / 'en'
        plt.rcParams['font.sans-serif'] = ['DejaVu Sans']
        exp2_plot.main(out)
    else:
        plt.rcParams['font.sans-serif'] = ['Microsoft YaHei', 'Noto Sans CJK SC', 'PingFang SC', 'SimHei', 'DejaVu Sans']
        overview_charts(out / 'zh')
    scores, errors, methods = prepare()
    for name, fig in [('plot2-4.svg', description_figure(scores, english)), ('plot2-5.svg', appendix_figure(english))]:
        fig.savefig(out / name, metadata={'Date': None})
        plt.close(fig)
        print(out / name)
    if not english:
        write_tables(out / 'exp2-tables.md', errors, methods)
        print(out / 'exp2-tables.md')


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--english', action='store_true', help='Render English figures under charts/en')
    main(english=parser.parse_args().english)
