# SPDX-License-Identifier: MIT AND LicenseRef-MITNC-1.0 AND LicenseRef-Team66-Reservation
# Copyright (c) 2026 CUHK AIMS5701 Team66 (2026-Term1)
"""Build paired tool pools for the local ToolRet and BFCL inputs."""
import random


SEED = 42


def pair(source, case, query, target, original, catalog, group, seed):
    """Assign opaque IDs and preserve native order after removing extra cards."""
    rng = random.Random(f'{seed}:{case}')
    names = list(original)
    extras = rng.sample([name for name in catalog if name not in original], 40 - len(names))
    names.extend(extras)
    rng.shuffle(names)
    ids = dict(zip(names, rng.sample(range(1000, 10000), 40)))
    small, large = {}, {}
    for name in names:
        tool = f'Tool-{ids[name]}'
        if name in original:
            small[tool] = large[tool] = original[name]
        else:
            large[tool] = catalog[name]
    gold = f'Tool-{ids[target]}'
    return [(source, f'{case}:{pool}', query, gold, {'WithRealName': cards})
            for pool, cards in [(group, small), (40, large)]]
