# SPDX-License-Identifier: MIT AND LicenseRef-MITNC-1.0 AND LicenseRef-Team66-Reservation
# Copyright (c) 2026 CUHK AIMS5701 Team66 (2026-Term1)
"""MetaTool Similar: paired candidate filtering and single-tool selection."""
import ast
import hashlib
import json
import random
import re
import sys
from pathlib import Path

from utils import api, paired_experiment

# MetaTool Task 2, Subtask 1 (Similar): https://arxiv.org/abs/2310.03128
# URL records provenance only; read the local snapshot (see exp3_input.LICENSE).
REV = '35e81bb7576826e980c80fed8f8c0a2b4a1e6fbb'
URL = f'https://raw.githubusercontent.com/HowieHwong/MetaTool/{REV}/dataset/tmp_dataset/Task2-Subtask1.json'
SHA = '618e882d3d443e11b5c6fb2c983057004c0b3d67056a56c82e8afccba1773ad6'
INPUT = Path(__file__).with_name('exp3_input.json')
SEED = 42
LIMIT = 10
MODELS = api.MODELS
POOLS = (10, 40)


def adapt(row):
    """Extract only the ten cards; assign IDs after shuffling to hide target position."""
    prompt = row['action_prompt'].split('[Examples Start]')[0]
    tools = re.findall(r'^\d+\. tool name: (.*?), tool description: (.+)$', prompt, re.M)
    if len(tools) != 10 or len({name for name, _ in tools}) != 10:
        raise ValueError('Invalid candidate list at index ' + str(row['index']))
    rng = random.Random(f"{SEED}:{row['index']}")
    rng.shuffle(tools)
    cards = {}
    gold = None
    for number, (name, raw) in zip(rng.sample(range(1000, 10000), 10), tools):
        descriptions = [raw]
        if raw.startswith("['") or raw.startswith('["'):
            descriptions = ast.literal_eval(raw)
        if not isinstance(descriptions, list) or not descriptions:
            raise ValueError('Missing tool description')
        tool = f'Tool-{number}'
        cards[tool] = name + '\n' + ' '.join(descriptions)
        if name == row['tool']:
            gold = tool
    if not gold:
        raise ValueError('Missing target')
    return 'Similar', str(row['index']), row['query'], gold, {'WithRealName': cards}


def card_name(text):
    """Return the case-folded tool name from a card's first line."""
    return text.split('\n', 1)[0].strip().casefold()


def load_cases(limit):
    """Validate the pinned release and sample without replacement."""
    raw = INPUT.read_bytes()
    if hashlib.sha256(raw).hexdigest() != SHA:
        raise ValueError('Unexpected MetaTool file checksum')
    rows = json.loads(raw)
    if sorted(r['index'] for r in rows) != list(range(995)):
        raise ValueError('Unexpected release indices')
    # Adapt all questions and collect distinct cards for expanded-pool distractors.
    originals = [adapt(row) for row in rows]
    catalog = {}
    for _, _, _, _, variants in originals:
        for text in variants['WithRealName'].values():
            catalog.setdefault(card_name(text), text)

    # Shuffle with seed 42, then build adjacent original-10 / expanded-40 pairs.
    random.Random(SEED).shuffle(originals)
    cases = []
    for paper, case, query, gold, variants in originals[:limit]:
        cards = variants['WithRealName']
        names = {card_name(text) for text in cards.values()}
        rng = random.Random(f'{SEED}:expand:{case}')
        unseen = [text for name, text in catalog.items() if name not in names]
        extras = rng.sample(unseen, 30)
        expanded = list(cards.items())
        used = set(cards)
        for text in extras:
            tool = f'Tool-{rng.randrange(1000, 10000)}'
            while tool in used:
                tool = f'Tool-{rng.randrange(1000, 10000)}'
            used.add(tool)
            # Random insertion preserves the original ten IDs and their relative order.
            expanded.insert(rng.randrange(len(expanded) + 1), (tool, text))
        cases.append((paper, case + ':10', query, gold, variants))
        cases.append((paper, case + ':40', query, gold, {'WithRealName': dict(expanded)}))
    return cases


def main():
    """Prepare the plan, prompt for a key, and run selection."""
    if not 1 <= LIMIT <= 995 or not MODELS or len(set(MODELS)) != len(MODELS):
        raise SystemExit('Expected 1 to 995 questions and distinct models')
    # Compare each original set of similar tools with its expanded pool.
    cases = load_cases(LIMIT)
    jobs, elapsed = paired_experiment.prepare_pairs(cases, MODELS, POOLS)
    calls = len(jobs) * len(MODELS)
    key = api.read_key()
    first = api.read_start(calls)
    source = dict(input=INPUT.name, source=URL, sha256=SHA)
    out = paired_experiment.save_plan(3, source, MODELS, POOLS, len(cases) // 2, calls, first, elapsed)
    paired_experiment.run(out, jobs, MODELS, key, first)


if __name__ == '__main__':
    if sys.argv[1:]:
        raise SystemExit('This experiment accepts no arguments.')
    main()
