# SPDX-License-Identifier: MIT AND LicenseRef-MITNC-1.0 AND LicenseRef-Team66-Reservation
# Copyright (c) 2026 CUHK AIMS5701 Team66 (2026-Term1)
"""BFCL Live Multiple: select a function without scoring arguments or execution."""
import json
import random
from pathlib import Path

from utils import api, paired_experiment
from utils.external import SEED, pair

# Local snapshots from this pinned Hugging Face revision:
# https://huggingface.co/datasets/gorilla-llm/Berkeley-Function-Calling-Leaderboard
REPO = 'gorilla-llm/Berkeley-Function-Calling-Leaderboard'
REV = '61fc0608cfd831fcfbbaa676ebdfef0ed963eeda'
INPUT = Path(__file__).with_name('exp5_input.json')
ANSWERS = Path(__file__).with_name('exp5_answers.json')
LIMIT = 10
MODELS = api.MODELS


def card(function):
    """Expose the public schema only, never the reference argument values."""
    return json.dumps(function, ensure_ascii=False, separators=(',', ':'))


def adapt(row, answer, catalog):
    """Require one user message and one unambiguous reference function."""
    # Keep only a single user turn with exactly one reference function ID.
    turns = row['question']
    if len(turns) != 1 or len(turns[0]) != 1 or turns[0][0]['role'] != 'user':
        return None
    if len(answer) != 1 or len(answer[0]) != 1:
        return None
    gold = next(iter(answer[0]))
    # Keep a 2-39 tool native set so the shared pair helper can add distinct names to 40.
    original = {function['name']: card(function) for function in row['function']}
    if gold not in original or not 2 <= len(original) < 40 or len(original) != len(row['function']):
        return None
    return pair('BFCL', row['id'], turns[0][0]['content'], gold, original, catalog,
                group='native', seed=SEED)


def load_cases(limit):
    """Join questions and possible answers by upstream ID rather than file order."""
    with INPUT.open(encoding='utf-8') as stream:
        questions = [json.loads(line) for line in stream]
    with ANSWERS.open(encoding='utf-8') as stream:
        answers = {row['id']: row['ground_truth'] for row in map(json.loads, stream)}
    catalog = {}
    for row in questions:
        for function in row['function']:
            catalog.setdefault(function['name'], card(function))
    random.Random(SEED).shuffle(questions)
    if not 1 <= limit <= len(questions):
        raise ValueError('Invalid BFCL sample size')
    cases = []
    for row in questions:
        # One upstream question ID has no exact answer ID in this revision.
        paired = adapt(row, answers.get(row['id'], []), catalog)
        if paired:
            cases.extend(paired)
        if len(cases) == 2 * limit:
            return cases
    raise ValueError(f'Only {len(cases) // 2} eligible BFCL questions')


def main():
    """Keep each BFCL question's original function set as its own control."""
    pools = ('native', 40)
    cases = load_cases(LIMIT)
    jobs, elapsed = paired_experiment.prepare_pairs(cases, MODELS, pools)
    calls = len(jobs) * len(MODELS)
    key = api.read_key()
    first = api.read_start(calls)
    source = dict(source=REPO, revision=REV, input=INPUT.name, answers=ANSWERS.name)
    out = paired_experiment.save_plan(5, source, MODELS, pools, len(cases) // 2, calls, first, elapsed)
    paired_experiment.run(out, jobs, MODELS, key, first)


if __name__ == '__main__':
    main()
