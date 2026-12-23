# SPDX-License-Identifier: MIT AND LicenseRef-MITNC-1.0 AND LicenseRef-Team66-Reservation
# Copyright (c) 2026 CUHK AIMS5701 Team66 (2026-Term1)
"""Shared paired-pool runner for Exp3–5 external benchmarks."""
import csv
import json
from datetime import datetime
from pathlib import Path
from time import perf_counter, sleep

from utils import api, experiment_io, retrieval, selection_results


ROOT = Path(__file__).resolve().parents[1]


def prepare(cases):
    """Freeze the same presentation order for each method and model."""
    encoder = retrieval.cached_model(retrieval.ENCODER)
    reranker = retrieval.cached_model(retrieval.RERANKER)
    ranks = retrieval.build_rankings(cases, encoder, reranker)[0]
    jobs = []
    for _, case, query, gold, variants in cases:
        cards = variants['WithRealName']
        for method, (ranker, rule) in retrieval.RULES.items():
            data = retrieval.dataset(case, query, gold, cards, ranks[case][ranker], rule)
            _, public = next(iter(data.inputs()))
            ids = [tool for tool, _ in public[1]]
            info = dict(case_id=case, pool_size=len(cards), method=method,
                        candidates=' '.join(ids), size=len(ids), hit=gold in ids,
                        fallback=data.fallback[case])
            jobs.append((info, data, public))
    return jobs


def run(out, jobs, models, key, first=1):
    """Make one call per job, checkpoint scores and stop on the first service failure."""
    groups = {}
    planned = len(jobs) * len(models)
    current = 0
    executed = 0
    retry_count = 0
    with (out / 'rows.csv').open('x', newline='', encoding='utf-8') as stream:
        writer = None
        for info, data, public in jobs:
            for model in models:
                current += 1
                if current < first:
                    continue
                started = perf_counter()
                attempts = 0
                while True:
                    result = api.complete(model, key, public)
                    attempts += 1
                    status = result[-1]
                    retryable = status is None or status in (408, 429) or (
                        status is not None and 500 <= status < 600)
                    if not retryable or attempts > len(api.RETRY_DELAYS):
                        break
                    delay = api.RETRY_DELAYS[attempts - 1]
                    retry_count += 1
                    print('Retry: status {}, wait {}s.'.format(
                        status if status is not None else 'unavailable', delay), flush=True)
                    sleep(delay)
                case, pool = info['case_id'].rsplit(':', 1)
                variant = 'expanded' if pool == '40' else 'original'
                job = (model, 1, info['case_id'], info['method'], variant)
                row = {**info, **selection_results.record(
                    data, job, result, perf_counter() - started)}
                row['case_id'] = case
                if writer is None:
                    writer = csv.DictWriter(stream, fieldnames=list(row))
                    writer.writeheader()
                writer.writerow(row)
                stream.flush()
                executed += 1
                print('{}/{} {} {} {} {}'.format(
                    current, planned, model, info['case_id'], info['method'],
                    row['outcome']), flush=True)
                for field, value in row.items():
                    if value is None:
                        row[field] = ''
                groups.setdefault((pool, model, info['method']), []).append(row)
                if row['outcome'] == 'backend_error':
                    status = result[-1] if result[-1] is not None else 'unavailable'
                    print('HTTP status: {}'.format(status), flush=True)
                    print('Stopping after client error.', flush=True)
                    raise SystemExit('Stopped after service error; status: ' + str(result[-1]))
    summary = [dict(pool_size=pool, model=model, method=method,
                    **selection_results.summarize(rows))
               for (pool, model, method), rows in groups.items()]
    experiment_io.write_csv(out / 'summary.csv', list(summary[0]), summary)
    print('Results: {}; calls: {}; retries: {}; errors: {}'.format(
        out, executed, retry_count,
        sum(row['backend_errors'] for row in summary)), flush=True)


def prepare_pairs(cases, models, pools):
    """Validate matched questions and report retrieval hits before any API calls."""
    limit = len(cases) // 2
    if not limit or not models or len(set(models)) != len(models):
        raise ValueError('Expected paired cases and distinct models')
    for small, large in zip(cases[::2], cases[1::2]):
        if (small[2:4] != large[2:4]
                or small[1].rsplit(':', 1)[0] != large[1].rsplit(':', 1)[0]):
            raise ValueError('Mismatched pair')
    if len({case[1] for case in cases}) != len(cases) or len(cases) % 2:
        raise ValueError('Duplicate or incomplete cases')
    print('Preparing: {} questions, {} models'.format(limit, len(models)), flush=True)
    started = perf_counter()
    jobs = prepare(cases)
    elapsed = perf_counter() - started
    print('Prepared in {:.2f}s'.format(elapsed), flush=True)
    calls = len(jobs) * len(models)
    print('Models:', models, 'Planned calls:', calls, flush=True)
    for pool in pools:
        for method in retrieval.RULES:
            hits = sum(info['hit'] for info, _, _ in jobs
                       if info['method'] == method and info['case_id'].endswith(f':{pool}'))
            print(pool, method, 'hits:', hits, '/', limit)
    return jobs, elapsed


def save_plan(number, metadata, models, pools, limit, calls, first, elapsed):
    """Record the benchmark revision and request range before starting the chunk."""
    print('Starting at {}/{} (inclusive).'.format(first, calls), flush=True)
    out = ROOT / 'output' / datetime.now().strftime(f'exp{number}-%Y%m%d-%H%M%S-%f')
    out.mkdir(parents=True)
    print('Output:', out, flush=True)
    config = dict(metadata, limit=limit, models=models, encoder=retrieval.ENCODER,
                  reranker=retrieval.RERANKER, seed=42, planned_calls=calls,
                  first_request=first, chunk_calls=calls - first + 1,
                  pool_sizes=pools, methods=retrieval.RULES, prepare_seconds=elapsed)
    (out / 'config.json').write_text(json.dumps(config, default=str, indent=2), encoding='utf-8')
    return out
