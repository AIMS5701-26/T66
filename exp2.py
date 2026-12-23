# SPDX-License-Identifier: MIT AND LicenseRef-MITNC-1.0 AND LicenseRef-Team66-Reservation
# Copyright (c) 2026 CUHK AIMS5701 Team66 (2026-Term1)
"""Compare fixed candidate lists and three tool descriptions on the experiment 1 cases."""

import argparse
import csv
import hashlib
import json
from concurrent.futures import FIRST_COMPLETED, ThreadPoolExecutor, wait
from pathlib import Path
from statistics import mean
from time import perf_counter, sleep

from utils import api, experiment_io
from utils.retrieval import (ENCODER, GAP, POOL, RERANKER, RULES, build_rankings,
                             cached_model, dataset, download_snapshot, rerank)
from utils.selection_results import record, summarize
from utils.tool_cases import PAPERS, pair_cases


ROOT = Path(__file__).resolve().parent
CATALOG = 'exp1&2&6_input_a.csv'
SLOTS = 'exp1&2_input_b.csv'
QUESTIONS = 'exp1&2_input_c.csv'
SEED = 42
ROUNDS = 3
ROW_FIELDS = ('model', 'repeat', 'case_id', 'method', 'variant', 'prediction', 'outcome', 'correct',
              'prompt_tokens', 'completion_tokens', 'reasoning_tokens', 'select_seconds', 'status')
RESULT_FIELDS = ['model', 'paper', 'case_id', 'condition', 'prediction', 'correct', 'outcome',
                 'select_seconds', 'prompt_tokens', 'completion_tokens', 'reasoning_tokens']
# Number of lines shown, including the real name.
DISPLAY = {'D0': 2, 'D1': 3, 'D2': 4}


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
    """Reconstruct the Exp1 papers before varying retrieval and description length."""
    root = Path(data_dir)
    tools = read_csv(root / CATALOG, ('tool_id',))
    slots = read_csv(root / SLOTS, ('slot',) + PAPERS)
    questions = read_csv(root / QUESTIONS, ('paper', 'case_id', 'query', 'gold'))
    return pair_cases(tools, slots, questions, seed)


def digest(path):
    """Fingerprint an input file for the run manifest."""
    return hashlib.sha256(path.read_bytes()).hexdigest()


def input_hashes():
    """Pin only the three English inputs. All responses are new."""
    return {name: digest(ROOT / name) for name in (CATALOG, SLOTS, QUESTIONS)}


def display(public, variant):
    """Trim the exp1 card only after selection. Preserve the IDs and order."""
    query, cards = public
    shown = []
    for tool, text in cards:
        fields = text.split('\n')
        if len(fields) != 4:
            raise ValueError('Expected name, summary, distinction and boundary')
        shown.append((tool, '\n'.join(fields[:DISPLAY[variant]])))
    return query, tuple(shown)


def prepare(cases, rankings):
    """Use the same frozen rankings for offline checks and every live run."""
    datasets = {}
    rows = []
    for paper, case, query, gold, variants in cases:
        cards = variants['WithRealName']
        if any(text.count('\n') != 3 for text in cards.values()):
            raise ValueError('Expected one line per field')
        if rankings[case]['paper'] != paper:
            raise ValueError('Wrong paper for ' + case)
        for method, (ranker, rule) in RULES.items():
            data = dataset(case, query, gold, cards, rankings[case][ranker], rule)
            datasets[case, method] = data
            _, (_, offered) = next(iter(data.inputs()))
            ids = [tool for tool, _ in offered]
            rows.append({'paper': paper, 'case_id': case, 'method': method,
                         'candidates': ' '.join(ids), 'size': len(ids),
                         'hit': gold in ids if gold else None, 'fallback': data.fallback[case]})
    return datasets, rows


def prepare_run(directory):
    """Freeze rankings once for all models, rounds and descriptions."""
    cases = load_cases(ROOT, SEED)
    if len(cases) != 20 or len({row[1] for row in cases}) != 20:
        raise ValueError('Expected 20 unique case IDs')
    if directory.exists():
        raise FileExistsError(directory)
    encoder = cached_model(ENCODER)
    reranker = cached_model(RERANKER)
    ranks, count, elapsed = build_rankings(cases, encoder, reranker)
    _, rows = prepare(cases, ranks)
    manifest = {'seed': SEED, 'rules': RULES, 'rrf_constant': 60, 'input_sha256': input_hashes(),
                'encoder_sha256': digest(encoder / 'model.safetensors'),
                'reranker_sha256': digest(reranker / 'model.safetensors'),
                'pool': POOL, 'models': api.MODELS, 'rounds': ROUNDS, 'display': DISPLAY,
                'encoder_texts': count, 'encode_seconds': elapsed, 'rankings': ranks}
    directory.mkdir(parents=True, exist_ok=False)
    (directory / 'plan.json').write_text(json.dumps(manifest, indent=2), encoding='utf-8')
    experiment_io.write_csv(directory / 'candidates.csv', list(rows[0]), rows)
    for name in RULES:
        group = [row for row in rows if row['method'] == name]
        hits = sum(row['hit'] is True for row in group)
        size = mean(row['size'] for row in group)
        print(name, 'hits', hits, 'mean size', size)


def schedule(cases):
    """Alternate the display order across rounds for each question."""
    jobs = []
    variants = list(DISPLAY)
    for repeat in range(1, ROUNDS + 1):
        for index, case in enumerate(cases):
            start = (index + repeat - 1) % len(variants)
            for method in RULES:
                for variant in variants[start:] + variants[:start]:
                    for model in api.MODELS:
                        jobs.append((model, repeat, case[1], method, variant))
    return jobs


def job_key(row):
    """Identify a single planned call."""
    return row['model'], int(row['repeat']), row['case_id'], row['method'], row['variant']


def request(job, datasets, key):
    """Use the Exp1 selector with two independent retries per request."""
    model, _, case, method, variant = job
    data = datasets[case, method]
    _, public = next(iter(data.inputs()))
    shown = display(public, variant)
    started = perf_counter()
    attempts = 0
    while True:
        result = api.complete(model, key, shown)
        attempts += 1
        status = result[-1]
        retryable = status is None or status in (408, 429) or (
            status is not None and 500 <= status < 600)
        if not retryable or attempts > len(api.RETRY_DELAYS):
            break
        delay = api.RETRY_DELAYS[attempts - 1]
        print('Retry: status {}, wait {}s.'.format(
            status if status is not None else 'unavailable', delay), flush=True)
        sleep(delay)
    return record(data, job, result, perf_counter() - started)


def load_run(directory):
    """Check the plan and re-score saved calls before resuming or reporting."""
    path = directory / 'plan.json'
    stamp = directory / 'plan.sha256'
    if stamp.exists() and stamp.read_text() != digest(path):
        raise ValueError('Plan changed')
    plan = json.loads(path.read_text(encoding='utf-8'))
    rules = {name: list(rule) for name, rule in RULES.items()}
    if (plan['input_sha256'] != input_hashes() or plan['seed'] != SEED or plan['rules'] != rules
            or plan['models'] != list(api.MODELS) or plan['rounds'] != ROUNDS or plan['display'] != DISPLAY):
        raise ValueError('Inputs or rules changed since ranking')
    cases = load_cases(ROOT, SEED)
    datasets, candidates = prepare(cases, plan['rankings'])
    with (directory / 'candidates.csv').open(encoding='utf-8', newline='') as stream:
        saved = list(csv.DictReader(stream))
    if len(saved) != len(candidates):
        raise ValueError('Candidate lists no longer match')
    for row, original in zip(candidates, saved):
        if original != {k: '' if v is None else str(v) for k, v in row.items()}:
            raise ValueError('Candidate mismatch for ' + row['case_id'])

    jobs = schedule(cases)
    path = directory / 'rows.csv'
    if not path.exists():
        return datasets, jobs, []
    if not stamp.exists():
        raise ValueError('Missing plan fingerprint')
    with path.open(encoding='utf-8', newline='') as stream:
        rows = list(csv.DictReader(stream))
    planned = set(jobs)
    for row in rows:
        key = job_key(row)
        if key not in planned or row['status'] == 'exp1':
            raise ValueError('Unexpected or duplicate row')
        planned.remove(key)
        case, method = row['case_id'], row['method']
        prediction = row['prediction'] if row['status'] == '200' else None
        score = datasets[case, method].score(case, prediction)
        if str(score['correct']) != row['correct'] or score['outcome'] != row['outcome']:
            raise ValueError('Score mismatch')
        row.update(paper=plan['rankings'][case]['paper'], size=len(score['candidates']), hit=score['hit'])
    return datasets, jobs, rows


def run(directory, max_calls, workers):
    """Skip saved jobs and stop at the cumulative call limit."""
    datasets, jobs, rows = load_run(directory)
    completed = {job_key(row) for row in rows}
    print('Scheduled:', len(jobs), 'already called:', len(completed), flush=True)
    potential = [(index, job) for index, job in enumerate(jobs[:max_calls], 1)
                 if job not in completed]
    if not potential:
        return
    key = api.read_key()
    first = api.read_start(len(jobs))
    print('Starting at {}/{} (inclusive).'.format(first, len(jobs)), flush=True)
    remaining = [job for index, job in potential if index >= first]
    if not remaining:
        print('No requests selected.', flush=True)
        return
    path = directory / 'rows.csv'
    if not path.exists():
        (directory / 'plan.sha256').write_text(digest(directory / 'plan.json'))
    done = max(len(completed), first - 1)
    with path.open('a', encoding='utf-8', newline='') as stream, ThreadPoolExecutor(workers) as pool:
        writer = csv.DictWriter(stream, fieldnames=ROW_FIELDS)
        if stream.tell() == 0:
            writer.writeheader()
        pending = set()
        errors = []
        stop = False
        sent = 0
        while pending or (sent < len(remaining) and not stop):
            while len(pending) < workers and sent < len(remaining) and not stop:
                pending.add(pool.submit(request, remaining[sent], datasets, key))
                sent += 1
            finished, pending = wait(pending, return_when=FIRST_COMPLETED)
            for future in finished:
                row = future.result()
                writer.writerow(row)
                stream.flush()
                done += 1
                print('{}/{} {} {} {} {}/R{} {}'.format(
                    done, len(jobs), row['model'], row['case_id'], row['method'],
                    row['variant'], row['repeat'], row['outcome']), flush=True)
                if row['status'] != 200:
                    status = row['status']
                    errors.append((row['model'], status))
                    if len(errors) >= 10 or (status is not None and status < 500):
                        stop = True
        if errors:
            print('Errors:', errors, flush=True)
            raise SystemExit('Review service failures. No automatic retries.')
    print('Results: {}; calls: {}; errors: {}'.format(
        directory, done - len(completed), len(errors)), flush=True)


def write_results(directory):
    """Write the exp1 archive format and the four experiment 2 breakdowns."""
    _, jobs, rows = load_run(directory)
    if len(rows) != len(jobs):
        raise ValueError('Incomplete matrix')
    results = []
    by_condition = {}
    for row in rows:
        method, variant = row['method'], row['variant']
        by_condition.setdefault((method, variant), []).append(row)
        row['condition'] = f"{method}/{variant}/R{row['repeat']}"
        results.append({field: row[field] for field in RESULT_FIELDS})

    groups = []
    for method, variant in sorted(by_condition):
        subset = by_condition[method, variant]
        keys = {'method': method, 'variant': variant}
        groups.append({**keys, 'split': 'overall', 'value': 'all', **summarize(subset)})
        for field in ('model', 'paper', 'repeat'):
            for value in sorted({r[field] for r in subset}):
                group = [r for r in subset if r[field] == value]
                groups.append({**keys, 'split': field, 'value': value, **summarize(group)})
    experiment_io.write_csv(directory / 'result.csv', RESULT_FIELDS, results)
    experiment_io.write_csv(directory / 'summary.csv', list(groups[0]), groups)
    print('Results:', len(results), 'summaries:', len(groups))


def main(argv=None):
    """Require an explicit call budget for live requests."""
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest='command', required=True)
    offline = commands.add_parser('prepare', help='Cache models and rank tools in a new directory')
    offline.add_argument('directory', type=Path)
    live = commands.add_parser('run', help='Preview or resume a prepared run')
    live.add_argument('directory', type=Path)
    live.add_argument('--max-calls', type=int, default=0, choices=range(9001), metavar='0..9000')
    live.add_argument('--workers', type=int, default=5, choices=range(1, 31), metavar='1..30')
    summary = commands.add_parser('summary', help='Verify and summarize a complete run offline')
    summary.add_argument('directory', type=Path)
    args = parser.parse_args(argv)
    if args.command == 'prepare':
        prepare_run(args.directory)
    elif args.command == 'run':
        run(args.directory, args.max_calls, args.workers)
    else:
        write_results(args.directory)


if __name__ == '__main__':
    main()
