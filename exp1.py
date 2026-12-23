# SPDX-License-Identifier: MIT AND LicenseRef-MITNC-1.0 AND LicenseRef-Team66-Reservation
# Copyright (c) 2026 CUHK AIMS5701 Team66 (2026-Term1)
"""Load the paired tool-name dataset and run the fixed experiment against DashScope Beijing."""

import csv
import hashlib
import json
import sys
from datetime import datetime
from pathlib import Path
from time import perf_counter, sleep

from utils import api, experiment_io
from utils.simple_evaluation import SimpleDataset
from utils.tool_cases import PAPERS, pair_cases


CONDITIONS = ('WithRealName', 'WithoutRealName')
RETRY_DELAYS = api.RETRY_DELAYS
MODELS = api.MODELS
ROW_FIELDS = ('model', 'paper', 'case_id', 'condition', 'prediction', 'correct',
              'outcome', 'select_seconds', 'calls', 'prompt_tokens', 'completion_tokens',
              'reasoning_tokens')
SUMMARY_FIELDS = ('model', 'paper', 'condition', 'count', 'correct', 'accuracy',
                  'select_seconds', 'calls', 'prompt_tokens', 'prompt_tokens_coverage',
                  'completion_tokens', 'completion_tokens_coverage')


def read_csv(path, required):
    with path.open(encoding='utf-8-sig', newline='') as stream:
        reader = csv.DictReader(stream)
        fields = reader.fieldnames
        if not fields or len(fields) != len(set(fields)) or not set(required) <= set(fields):
            raise ValueError('Invalid CSV header: {}'.format(path))
        rows = list(reader)
    for row in rows:
        if None in row or any(not row[key] or not row[key].strip() for key in required):
            raise ValueError('Missing or extra CSV values: {}'.format(path))
        for key, value in row.items():
            if value is not None:
                row[key] = value.strip()
    return rows


def load_cases(data_dir, seed):
    """Keep the tool IDs and order fixed when switching from names to aliases."""
    root = Path(data_dir)
    tools = read_csv(root / 'exp1&2&6_input_a.csv', ('tool_id',))
    slots = read_csv(root / 'exp1&2_input_b.csv', ('slot',) + PAPERS)
    questions = read_csv(root / 'exp1&2_input_c.csv', ('paper', 'case_id', 'query', 'gold'))
    return pair_cases(tools, slots, questions, seed)


def prepare(cases):
    """Build and validate the paired datasets."""
    prepared = []
    seen = set()
    for paper, case_id, query, gold, variants in cases:
        if not isinstance(paper, str) or paper == 'ALL' or not isinstance(case_id, str):
            raise ValueError('Expected string paper and case ID; ALL is reserved')
        if (paper, case_id) in seen or set(variants) != set(CONDITIONS):
            raise ValueError('Duplicate case or invalid conditions')
        seen.add((paper, case_id))
        datasets = {}
        for condition in CONDITIONS:
            display = variants[condition]
            ranking = [(tool, None) for tool in display]
            datasets[condition] = SimpleDataset({case_id: query}, {case_id: gold},
                                                display, {case_id: ranking})
        prepared.append((paper, case_id, datasets))
    return prepared


def summarize(rows):
    """Aggregate results by model, paper, and condition."""
    groups = {}
    for row in rows:
        for paper, condition in ((row['paper'], row['condition']),
                                 (row['paper'], 'ALL'), ('ALL', row['condition']),
                                 ('ALL', 'ALL')):
            groups.setdefault((row['model'], paper, condition), []).append(row)
    summaries = []
    for (model, paper, condition), items in groups.items():
        correct = sum(row['correct'] for row in items)
        result = {'model': model, 'paper': paper, 'condition': condition,
                  'count': len(items), 'correct': correct, 'accuracy': correct / len(items),
                  'select_seconds': sum(row['select_seconds'] for row in items),
                  'calls': sum(row['calls'] for row in items)}
        for field in ('prompt_tokens', 'completion_tokens'):
            values = [row[field] for row in items if row[field] is not None]
            result[field] = sum(values) if values else None
            result[field + '_coverage'] = len(values)
        summaries.append(result)
    return summaries


def main(argv=None):
    """Prompt for an API key, run all models and conditions, and save results."""
    if argv is None:
        argv = sys.argv[1:]
    if argv:
        raise SystemExit('This experiment accepts no arguments.')
    root = Path(__file__).resolve().parent
    cases = load_cases(root, 42)
    if len(cases) != 20:
        raise ValueError('Expected exactly 20 cases')
    prepared = prepare(cases)
    input_json = json.dumps(cases, ensure_ascii=False, separators=(',', ':'))
    input_version = hashlib.sha256(input_json.encode('utf-8')).hexdigest()
    planned_calls = len(prepared) * len(CONDITIONS) * len(MODELS)
    max_calls = planned_calls * (1 + len(RETRY_DELAYS))
    print('Plan: {} cases, {} conditions, {} models, {} initial calls, up to {} API calls; '
          'retries per request: {}, delays {} seconds.'.format(
              len(prepared), len(CONDITIONS), len(MODELS), planned_calls, max_calls,
              len(RETRY_DELAYS), RETRY_DELAYS), flush=True)
    key = api.read_key()
    first = api.read_start(planned_calls)
    print('Starting at {}/{} (inclusive).'.format(first, planned_calls), flush=True)
    out = root / 'output' / ('exp1-' + datetime.now().strftime('%Y%m%d-%H%M%S-%f'))
    out.mkdir(parents=True, exist_ok=False)
    config = {'seed': 42, 'models': MODELS, 'data_dir': str(root),
              'input_version': 'sha256:' + input_version, 'planned_calls': planned_calls,
              'first_request': first, 'chunk_calls': planned_calls - first + 1,
              'max_calls': max_calls, 'max_retries_per_request': len(RETRY_DELAYS),
              'retry_delays_seconds': RETRY_DELAYS,
              'retry_statuses': ['network_error', 408, 429, '5xx'],
              'endpoint': 'https://dashscope.aliyuncs.com/compatible-mode/v1/chat/completions'}
    with (out / 'config.json').open('x', encoding='utf-8') as stream:
        json.dump(config, stream, ensure_ascii=False, indent=2)
        stream.write('\n')

    rows = []
    experiment_io.write_csv(out / 'rows.csv', ROW_FIELDS, rows)
    experiment_io.write_csv(out / 'summary.csv', SUMMARY_FIELDS, [])
    stop = False
    retries_used = 0
    position = 0
    for model in MODELS:
        for index, (paper, case_id, datasets) in enumerate(prepared):
            conditions = CONDITIONS if index % 2 == 0 else CONDITIONS[::-1]
            for condition in conditions:
                position += 1
                if position < first:
                    continue
                dataset = datasets[condition]
                public = next(iter(dataset.inputs()))[1]
                started = perf_counter()
                calls = 0
                while True:
                    prediction, prompt_tokens, completion_tokens, reasoning_tokens, status = api.complete(model, key, public)
                    calls += 1
                    retryable = status is None or status in (408, 429) or 500 <= status < 600
                    if not retryable or calls > len(RETRY_DELAYS):
                        break
                    delay = RETRY_DELAYS[calls - 1]
                    retries_used += 1
                    print('Retry: status {}, wait {}s.'.format(
                        status if status is not None else 'unavailable', delay), flush=True)
                    sleep(delay)
                elapsed = perf_counter() - started
                score = dataset.score(case_id, prediction)
                if score['outcome'] in ('invalid_output', 'backend_error'):
                    prediction = None
                rows.append({'model': model, 'paper': paper, 'case_id': case_id,
                             'condition': condition, 'prediction': prediction,
                             'correct': score['correct'], 'outcome': score['outcome'],
                             'select_seconds': elapsed, 'calls': calls,
                             'prompt_tokens': api.token_count(prompt_tokens),
                             'completion_tokens': api.token_count(completion_tokens),
                             'reasoning_tokens': api.token_count(reasoning_tokens)})
                experiment_io.write_csv(out / 'rows.csv', ROW_FIELDS, rows)
                experiment_io.write_csv(out / 'summary.csv', SUMMARY_FIELDS, summarize(rows))
                print('{}/{} {} {}/{} {} {}'.format(
                    position, planned_calls, model, paper, case_id, condition, score['outcome']), flush=True)
                if status != 200:
                    print('HTTP status: {}'.format(status if status is not None else 'unavailable'), flush=True)
                if status is not None and 400 <= status < 500:
                    print('Stopping after client error.', flush=True)
                    stop = True
                    break
            if stop:
                break
        if stop:
            break
    errors = sum(row['outcome'] in ('invalid_output', 'backend_error') for row in rows)
    print('Results: {}; calls: {}; retries: {}; errors: {}'.format(
        out, sum(row['calls'] for row in rows), retries_used, errors), flush=True)


if __name__ == '__main__':
    main()
