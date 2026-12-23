# SPDX-License-Identifier: MIT AND LicenseRef-MITNC-1.0 AND LicenseRef-Team66-Reservation
# Copyright (c) 2026 CUHK AIMS5701 Team66 (2026-Term1)
"""ToolRet Code: selection from nested same-source sets, not full-corpus retrieval."""
import io
import json
import random
from collections import defaultdict
from pathlib import Path
from zipfile import ZipFile

from utils import api, paired_experiment
from utils.external import SEED, pair

# ToolRet, ACL 2025: https://aclanthology.org/2025.findings-acl.1258/
# Local snapshots in exp4_input.zip come from these pinned Hugging Face revisions.
TOOLS = 'e06c38c75612b6536bd959e08cdd345894aba6a7'
QUERIES = 'b8c76ad3349ff17497b6bdb28bb5b8f61a0f6445'
SOURCES = ('craft-math-algebra', 'craft-tabmwp', 'craft-vqa', 'gorilla-huggingface',
           'gorilla-pytorch', 'gorilla-tensor', 'toolink')
INPUT = Path(__file__).with_name('exp4_input.zip')
LIMIT = 10
MODELS = api.MODELS


def target(labels):
    """Never treat jointly relevant tools as interchangeable answers."""
    return labels[0]['id'] if len(labels) == 1 and labels[0].get('relevance', 1) > 0 else None


def parquet_rows(archive, name):
    """Read rows from one Parquet member without extracting the archive."""
    import pyarrow.parquet as pq
    return pq.ParquetFile(io.BytesIO(archive.read(name))).read().to_pylist()


def load_cases(limit):
    """Sample only single-label requests with enough same-source tools."""
    with ZipFile(INPUT) as archive:
        catalogs = defaultdict(dict)
        for row in parquet_rows(archive, 'tools.parquet'):
            source = row['id'].rsplit('_tool_', 1)[0].lower().replace('_', '-')
            catalogs[source][row['id']] = row['documentation']
        eligible = []
        for source in SOURCES:
            for row in parquet_rows(archive, f'queries-{source}.parquet'):
                gold = target(json.loads(row['labels']))
                if gold in catalogs[source] and len(catalogs[source]) >= 40:
                    eligible.append((source, row['id'], row['query'], gold))
    print('Eligible ToolRet questions:', len(eligible))
    if not 1 <= limit <= len(eligible):
        raise ValueError('Invalid ToolRet sample size')
    # Shuffle with seed 42, then sample nine same-source distractors and pair each 10/40 pool.
    random.Random(SEED).shuffle(eligible)
    cases = []
    for source, case, query, gold in eligible[:limit]:
        catalog = catalogs[source]
        rng = random.Random(f'base:{SEED}:{case}')
        distractors = rng.sample([name for name in catalog if name != gold], 9)
        original = {name: catalog[name] for name in [gold] + distractors}
        paired = pair(source, case, query, gold, original, catalog, group=10, seed=SEED)
        cases.extend(paired)
    return cases


def main():
    """Compare two pool sizes drawn from the same ToolRet source."""
    pools = (10, 40)
    cases = load_cases(LIMIT)
    jobs, elapsed = paired_experiment.prepare_pairs(cases, MODELS, pools)
    calls = len(jobs) * len(MODELS)
    key = api.read_key()
    first = api.read_start(calls)
    source = dict(tools_revision=TOOLS, queries_revision=QUERIES, sources=SOURCES)
    out = paired_experiment.save_plan(4, source, MODELS, pools, len(cases) // 2, calls, first, elapsed)
    paired_experiment.run(out, jobs, MODELS, key, first)


if __name__ == '__main__':
    main()
