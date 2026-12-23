# SPDX-License-Identifier: MIT AND LicenseRef-MITNC-1.0 AND LicenseRef-Team66-Reservation
# Copyright (c) 2026 CUHK AIMS5701 Team66 (2026-Term1)
"""Simple evaluation task validation, candidate construction, and correctness scoring."""

from .baseline_ranking import cut, truncate


class SimpleDataset:
    """Simple evaluation dataset with fixed display cards and per-case outcome scoring."""

    def __init__(self, queries: dict, labels: dict, display: dict, rankings: dict, k=None, *,
                 rule=None, keep_display_order=False):
        """Validate inputs, apply the candidate cut rule, and build public cards."""
        if rule is not None and k is not None:
            raise ValueError('Choose k or rule')
        if rule is None:
            rule = {'kind': 'all'} if k is None else {'kind': 'fixed', 'k': k}
        if queries.keys() != labels.keys():
            raise ValueError('Case keys must match')
        for tool, text in display.items():
            if not isinstance(tool, str) or not tool.strip() or tool == 'NONE':
                raise ValueError('Invalid tool ID')
            if not isinstance(text, str):
                raise ValueError('Expected display text')
        for key, query in queries.items():
            if not isinstance(query, str):
                raise ValueError('Expected query text')
            gold = labels[key]
            if gold is not None and (not isinstance(gold, str) or gold not in display):
                raise ValueError('Expected one known tool ID or None')
        if queries.keys() != rankings.keys():
            raise ValueError('Case keys must match')
        self.fallback = {}
        self._labels = dict(labels)
        self._public = {}
        for key, query in queries.items():
            full = rankings[key]
            ids = truncate(full)
            if len(ids) != len(display) or set(ids) != display.keys():
                raise ValueError('Ranking must contain every tool exactly once')
            offered, self.fallback[key] = cut(full, rule)
            if keep_display_order:
                selected = set(offered)
                offered = [tool for tool in display if tool in selected]
            cards = tuple((tool, display[tool]) for tool in offered)
            self._public[key] = (query, cards)

    def inputs(self):
        """Return public query and candidate cards keyed by case ID."""
        return self._public.items()

    def score(self, key, prediction):
        """Score one prediction and report correctness, outcome, hit, and candidates."""
        gold = self._labels[key]
        query, cards = self._public[key]
        candidates = [tool for tool, text in cards]
        hit = None if gold is None else gold in candidates
        if prediction is None:
            outcome = 'backend_error'
        elif not isinstance(prediction, str) or (prediction != 'NONE' and prediction not in candidates):
            outcome = 'invalid_output'
        elif gold is None:
            outcome = 'correct_none' if prediction == 'NONE' else 'unnecessary_tool'
        elif prediction == gold:
            outcome = 'correct_tool'
        elif not hit:
            outcome = 'retrieval_miss'
        else:
            outcome = 'false_abstention' if prediction == 'NONE' else 'wrong_tool'
        return {'correct': outcome in ('correct_tool', 'correct_none'),
                'outcome': outcome, 'hit': hit, 'candidates': candidates}
