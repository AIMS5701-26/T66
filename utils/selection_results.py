# SPDX-License-Identifier: MIT AND LicenseRef-MITNC-1.0 AND LicenseRef-Team66-Reservation
# Copyright (c) 2026 CUHK AIMS5701 Team66 (2026-Term1)
"""Record selected outcomes and summarize simple-selection runs."""
from collections import Counter
from statistics import mean


def record(data, job, result, seconds):
    """Keep the score but discard any free-form response."""
    model, repeat, case, method, variant = job
    prediction, prompt, completion, reasoning, status = result
    score = data.score(case, prediction)
    if score['outcome'] in ('backend_error', 'invalid_output'):
        prediction = ''
    return {'model': model, 'repeat': repeat, 'case_id': case, 'method': method, 'variant': variant,
            'prediction': prediction, 'outcome': score['outcome'], 'correct': score['correct'],
            'prompt_tokens': prompt, 'completion_tokens': completion, 'reasoning_tokens': reasoning,
            'select_seconds': seconds, 'status': status}


def summarize(rows):
    """Report actual denominators, including rejection and format failures."""
    counts = Counter(row['outcome'] for row in rows)
    correct = counts['correct_tool'] + counts['correct_none']
    solvable = sum(row['hit'] is not None for row in rows)
    hits = sum(row['hit'] is True for row in rows)
    n = len(rows)
    result = {'n': n, 'correct': correct, 'accuracy': correct / n,
              'solvable': solvable, 'hits': hits, 'correct_tool': counts['correct_tool'],
              'no_tool': n - solvable, 'correct_none': counts['correct_none'],
              'wrong_tool': counts['wrong_tool'], 'false_abstention': counts['false_abstention'],
              'unnecessary_tool': counts['unnecessary_tool'], 'invalid': counts['invalid_output'],
              'backend_errors': counts['backend_error'], 'retrieval_miss': counts['retrieval_miss'],
              'mean_candidates': mean(row['size'] for row in rows)}
    for field in ('prompt_tokens', 'completion_tokens', 'select_seconds'):
        values = [float(row[field]) for row in rows if row[field] != '']
        result['mean_' + field] = mean(values) if values else None
        result[field + '_count'] = len(values)
    return result
