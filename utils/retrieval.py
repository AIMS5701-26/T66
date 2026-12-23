# SPDX-License-Identifier: MIT AND LicenseRef-MITNC-1.0 AND LicenseRef-Team66-Reservation
# Copyright (c) 2026 CUHK AIMS5701 Team66 (2026-Term1)
"""Shared candidate-ranking methods, model cache and SimpleDataset builder."""
import math
import os
from pathlib import Path
from time import perf_counter

from utils import baseline_ranking as ranking
from utils.simple_evaluation import SimpleDataset


ROOT = Path(__file__).resolve().parents[1]
ENCODER = 'sentence-transformers/all-MiniLM-L6-v2'
RERANKER = 'cross-encoder/ms-marco-MiniLM-L6-v2'
POOL = 10
GAP = {'kind': 'gap', 'start': 1, 'end': 8, 'min_top': 0.30, 'min_gap': 0.05, 'fallback': 5}
RULES = {
    'B0': ('B0', {'kind': 'all'}),
    'B1-3': ('B1', {'kind': 'fixed', 'k': 3}),
    'B1-5': ('B1', {'kind': 'fixed', 'k': 5}),
    'B2-3': ('B2', {'kind': 'fixed', 'k': 3}),
    'B2-5': ('B2', {'kind': 'fixed', 'k': 5}),
    'B3-3': ('B3', {'kind': 'fixed', 'k': 3}),
    'B3-5': ('B3', {'kind': 'fixed', 'k': 5}),
    'B4-3': ('B4', {'kind': 'fixed', 'k': 3}),
    'B4-5': ('B4', {'kind': 'fixed', 'k': 5}),
    'Ours': ('B2', GAP),
}


def dataset(case, query, gold, cards, ranks, rule):
    """Select by rank but preserve the paired presentation order."""
    return SimpleDataset({case: query}, {case: gold}, cards, {case: ranks},
                         rule=rule, keep_display_order=True)


def rerank(dense, scores):
    """Order B2's shortlist by cross-encoder logits and preserve dense order for ties."""
    if len(scores) != min(POOL, len(dense)) or not all(math.isfinite(s) for s in scores):
        raise ValueError('Expected one finite score per shortlisted tool')
    head = [(dense[i][0], score) for i, score in enumerate(scores)]
    head.sort(key=lambda pair: -pair[1])
    return head + [(tool, None) for tool, _ in dense[POOL:]]


def download_snapshot(repo_id, local_dir, cache_dir):
    """Download only the files needed for PyTorch inference."""
    from huggingface_hub import snapshot_download
    snapshot_download(repo_id, local_dir=local_dir, cache_dir=cache_dir, token=False,
                      allow_patterns=['*.json', '*.txt', 'model.safetensors'])


def cached_model(repo_id):
    """Share downloaded model snapshots under the project cache directory."""
    cache = ROOT / 'cache'
    os.environ['HF_HOME'] = str(cache)
    os.environ['HF_HUB_CACHE'] = str(cache / 'hub')
    os.environ['HF_XET_CACHE'] = str(cache / 'xet')
    os.environ['SENTENCE_TRANSFORMERS_HOME'] = str(cache / 'hub')
    folder = cache / repo_id.split('/')[-1]
    ready = folder / '.complete'
    if not ready.is_file() or not (folder / 'model.safetensors').is_file():
        download_snapshot(repo_id, local_dir=folder, cache_dir=cache / 'hub')
        ready.touch()
    return folder


def build_rankings(cases, encoder_path, reranker_path):
    """Encode unique texts once, then reuse both rankings across all conditions."""
    from sentence_transformers import CrossEncoder, SentenceTransformer
    from torch import nn

    encoder = SentenceTransformer(str(encoder_path), local_files_only=True,
                                  trust_remote_code=False, model_kwargs={'use_safetensors': True})
    cross = CrossEncoder(str(reranker_path), local_files_only=True,
                         trust_remote_code=False, model_kwargs={'use_safetensors': True},
                         activation_fn=nn.Identity())
    texts = set()
    for _, _, query, _, variants in cases:
        texts.add(query)
        texts.update(variants['WithRealName'].values())
    texts = sorted(texts)
    start = perf_counter()
    vectors = encoder.encode(texts, show_progress_bar=False).tolist()
    embeddings = dict(zip(texts, vectors))
    elapsed = perf_counter() - start
    results = {}
    for paper, case, query, _, variants in cases:
        cards = variants['WithRealName']
        start = perf_counter()
        sparse = ranking.rank('B1', query, cards)
        dense = ranking.rank('B2', query, cards, embeddings.__getitem__)
        fused = ranking.rrf(sparse, dense)
        split = perf_counter()
        pairs = [(query, cards[tool]) for tool, _ in dense[:POOL]]
        scores = cross.predict(pairs, show_progress_bar=False).tolist()
        refined = rerank(dense, scores)
        results[case] = {
            'paper': paper, 'B0': ranking.rank('B0', query, cards),
            'B1': sparse, 'B2': dense, 'B3': fused, 'B4': refined,
            'rank_seconds': split - start, 'rerank_seconds': perf_counter() - split,
        }
    return results, len(texts), elapsed
