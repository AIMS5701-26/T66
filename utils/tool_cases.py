# SPDX-License-Identifier: MIT AND LicenseRef-MITNC-1.0 AND LicenseRef-Team66-Reservation
# Copyright (c) 2026 CUHK AIMS5701 Team66 (2026-Term1)
"""Keep the Exp1 and Exp2 paper assignments and random draws identical."""
import random
import re


PAPERS = ('A', 'B', 'C', 'D')


def pair_cases(tools, slots, cases, seed):
    """Assign neutral IDs once per paper, then shuffle the questions with the same RNG."""
    tool_fields = ('tool_id', 'real_name', 'alias', 'summary', 'distinction', 'boundary')
    catalog = {}
    for tool in tools:
        tool_id = tool['tool_id']
        if tool_id in catalog or tool_id == 'NONE':
            raise ValueError('Duplicate or reserved tool ID: {}'.format(tool_id))
        catalog[tool_id] = tool
    source_ids = re.compile(r'(?<![A-Za-z0-9_])(?:' +
                            '|'.join(re.escape(key) for key in sorted(catalog, key=len, reverse=True)) +
                            r')(?![A-Za-z0-9_])') if catalog else None

    if len(slots) != 40 or len({row['slot'] for row in slots}) != 40:
        raise ValueError('Each paper must have 40 distinct slots')
    rng = random.Random(seed)
    papers = {}
    for paper in PAPERS:
        ids = [row[paper] for row in slots]
        if len(set(ids)) != 40 or any(tool_id not in catalog for tool_id in ids):
            raise ValueError('Paper {} must contain 40 distinct known tools'.format(paper))
        for tool_id in ids:
            if any(not catalog[tool_id].get(field, '').strip() for field in tool_fields):
                raise ValueError('Incomplete tool: {}'.format(tool_id))
        for field in ('real_name', 'alias'):
            if len({catalog[tool_id][field].casefold() for tool_id in ids}) != 40:
                raise ValueError('Duplicate {} in paper {}'.format(field, paper))
        neutral_numbers = rng.sample(range(1000, 10000), 40)
        neutral = {tool_id: 'Tool-{}'.format(number) for tool_id, number in zip(ids, neutral_numbers)}
        rng.shuffle(ids)
        variants = {'WithRealName': {}, 'WithoutRealName': {}}
        for tool_id in ids:
            tool = catalog[tool_id]
            description = '\n'.join(tool[field] for field in ('summary', 'distinction', 'boundary'))
            for variant, field in (('WithRealName', 'real_name'), ('WithoutRealName', 'alias')):
                display = tool[field] + '\n' + description
                if source_ids and source_ids.search(display):
                    raise ValueError('Source ID in display for {}'.format(tool_id))
                variants[variant][neutral[tool_id]] = display
        papers[paper] = (neutral, variants)

    # Translate gold IDs only after both name conditions have the same display order.
    seen = set()
    counts = {paper: [0, 0] for paper in PAPERS}
    questions = {paper: set() for paper in PAPERS}
    answers = {paper: set() for paper in PAPERS}
    output = []
    for case in cases:
        paper, case_id, query, gold = (case[key] for key in ('paper', 'case_id', 'query', 'gold'))
        if source_ids and source_ids.search(case_id + ' ' + query):
            raise ValueError('Source ID in case')
        key = (paper, case_id)
        if paper not in papers or key in seen:
            raise ValueError('Unknown paper or duplicate case: {}'.format(key))
        seen.add(key)
        if query.casefold() in questions[paper]:
            raise ValueError('Duplicate question: {}'.format(key))
        questions[paper].add(query.casefold())
        neutral, variants = papers[paper]
        if gold != 'NONE' and gold not in neutral:
            raise ValueError('Answer is not in paper: {}'.format(key))
        if gold != 'NONE':
            if gold in answers[paper]:
                raise ValueError('Repeated tool answer: {}'.format(key))
            answers[paper].add(gold)
        counts[paper][gold == 'NONE'] += 1
        output.append((paper, case_id, query, None if gold == 'NONE' else neutral[gold], variants))
    if any(counts[paper] != [4, 1] for paper in PAPERS):
        raise ValueError('Each paper requires four tool cases and one NONE case')
    rng.shuffle(output)
    return output
