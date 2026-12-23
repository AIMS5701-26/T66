# SPDX-License-Identifier: MIT AND LicenseRef-MITNC-1.0 AND LicenseRef-Team66-Reservation
# Copyright (c) 2026 CUHK AIMS5701 Team66 (2026-Term1)
"""Baseline ranking for B0 full catalog, B1 BM25, and B2 vectors, plus cut rules."""

import math
import re
from collections import Counter


def tokenize(text):
    """Split case-folded text into CJK single characters and other word tokens."""
    return re.findall(r'[\u3400-\u9fff]|[^\W_\u3400-\u9fff]+', text.casefold())


def bm25(query, documents):
    """Score documents against a query with the BM25 ranking formula."""
    counts = []
    df = Counter()
    total = 0
    for text in documents:
        words = tokenize(text)
        total += len(words)
        frequencies = Counter(words)
        counts.append(frequencies)
        df.update(frequencies.keys())
    n = len(counts)
    if not total:
        return [0.0] * n
    average = total / n
    terms = sorted(set(tokenize(query)).intersection(df))
    scores = []
    for frequencies in counts:
        norm = 1.2 * (0.25 + 0.75 * sum(frequencies.values()) / average)
        score = 0.0
        for term in terms:
            tf = frequencies[term]
            idf = math.log1p((n - df[term] + 0.5) / (df[term] + 0.5))
            score += idf * tf * 2.2 / (tf + norm)
        scores.append(score)
    return scores


def unit(vector):
    """Return the L2-normalized vector, rejecting zero or non-finite lengths."""
    values = [float(value) for value in vector]
    length = math.hypot(*values)
    if not length or not math.isfinite(length):
        raise ValueError('Expected a finite nonzero vector')
    return [value / length for value in values]


def rank(method: str, query: str, docs: dict, encode=None) -> list:
    """Rank all documents for a query using the chosen baseline method."""
    vectors = prepare(method, docs, encode)
    return rank_query(method, query, docs, vectors, encode)


def prepare(method, docs, encode):
    """Precompute normalized document vectors for B2, or validate B0/B1."""
    vectors = {}
    if method == 'B2' and callable(encode):
        for tool in sorted(docs):
            vectors[tool] = unit(encode(docs[tool]))
    elif method not in ('B0', 'B1'):
        raise ValueError('Unknown baseline or missing encoder')
    return vectors


def rank_query(method, query, docs, vectors, encode):
    """Score and sort document IDs for one query under the chosen method."""
    ids = sorted(docs)
    if method == 'B0':
        return [(tool, None) for tool in ids]
    if method == 'B1':
        scores = bm25(query, [docs[tool] for tool in ids])
    elif method == 'B2' and encode is not None:
        q = unit(encode(query))
        scores = []
        for tool in ids:
            d = vectors[tool]
            if len(q) != len(d):
                raise ValueError('Vector dimensions differ')
            scores.append(sum(a * b for a, b in zip(q, d)))
    else:
        raise ValueError('Unknown baseline or missing encoder')
    return sorted(zip(ids, scores), key=lambda pair: -pair[1])


def rrf(first, second):
    """Fuse two complete rankings of the same tools, with one-based ranks."""
    scores = {}
    for ranking in (first, second):
        seen = set()
        for position, (tool, _) in enumerate(ranking, start=1):
            if tool in seen:
                raise ValueError('Duplicate tool in ranking')
            seen.add(tool)
            scores[tool] = scores.get(tool, 0.0) + 1 / (60 + position)
    if len(first) != len(scores) or len(second) != len(scores):
        raise ValueError('Rankings must cover the same tools')
    return sorted(scores.items(), key=lambda pair: (-pair[1], pair[0]))


def truncate(ranking: list, k=None) -> list:
    """Return the first k tool IDs from a ranking, or all when k is None."""
    if k is not None and (type(k) is not int or k < 1):
        raise ValueError('Expected positive k or None')
    return [tool for tool, score in ranking[:k]]


def validate_rule(rule: dict):
    """Validate a candidate cut rule and its allowed parameters."""
    fields = {'all': set(), 'fixed': {'k'}, 'threshold': {'threshold', 'fallback'},
              'gap': {'start', 'end', 'min_gap', 'min_top', 'fallback'}}
    kind = rule.get('kind')
    if kind not in fields or set(rule) != fields[kind] | {'kind'}:
        raise ValueError('Unknown rule or unexpected parameters')
    for name in ('k', 'start', 'end', 'fallback'):
        if name not in rule or (name == 'fallback' and rule[name] == 'all'):
            continue
        if type(rule[name]) is not int or rule[name] < 1:
            raise ValueError('Expected positive integer: ' + name)
    for name in ('threshold', 'min_gap', 'min_top'):
        if name in rule and (type(rule[name]) not in (int, float) or not math.isfinite(rule[name])):
            raise ValueError('Expected finite number: ' + name)
    if kind == 'gap' and (rule['start'] > rule['end'] or rule['min_gap'] <= 0):
        raise ValueError('Invalid gap range or minimum')


def cut(ranking: list, rule: dict) -> tuple:
    """Apply a cut rule and return offered tool IDs plus an optional fallback reason."""
    validate_rule(rule)
    kind = rule['kind']
    if kind in ('all', 'fixed'):
        return truncate(ranking, rule.get('k')), None
    if not ranking or ranking[0][1] is None:
        raise ValueError('Dynamic cuts require scored tools')
    if kind == 'threshold':
        ids = [tool for tool, score in ranking if score > rule['threshold']]
        if ids:
            return ids, None
        reason = 'empty'
    elif ranking[0][1] < rule['min_top']:
        reason = 'low_top'
    else:
        best = 0
        positions = []
        for i in range(rule['start'], min(rule['end'] + 1, len(ranking))):
            gap = ranking[i - 1][1] - ranking[i][1]
            if gap > best:
                best = gap
                positions = [i]
            elif gap == best:
                positions.append(i)
        if best < rule['min_gap']:
            reason = 'no_gap'
        elif len(positions) != 1:
            reason = 'ambiguous'
        else:
            return truncate(ranking, positions[0]), None
    if rule['fallback'] == 'all':
        return sorted(truncate(ranking)), reason
    return truncate(ranking, rule['fallback']), reason
