# SPDX-License-Identifier: MIT AND LicenseRef-MITNC-1.0 AND LicenseRef-Team66-Reservation
# Copyright (c) 2026 CUHK AIMS5701 Team66 (2026-Term1)
"""Select tool sets through bounded searches on the Multi development cases."""
import csv
import hashlib
import http.client
import json
import os
import random
import re
import sqlite3
import sys
from collections import Counter
from contextlib import closing
from datetime import datetime
from itertools import combinations, product
from pathlib import Path
from statistics import mean
from time import perf_counter, sleep

from utils import api, baseline_ranking as rank, retrieval
from utils.experiment_io import write_csv


ROOT = Path(__file__).resolve().parent
CATALOG = 'exp1&2&6_input_a.csv'
QUESTIONS = 'exp6_input_b.csv'
ANSWERS = 'exp6_answers.csv'
FIELDS = ('real_name', 'alias', 'summary', 'distinction', 'boundary')
CASES = ('M02', 'M03', 'M04', 'M05', 'M06', 'M07', 'M08', 'M11')
SEED = 42
SEARCH_LIMIT = 6
CARD_LIMIT = 30
# 40 B0 submissions and 360 sessions of at most seven turns, including two retries per turn.
MAX_REQUESTS = 7680
TIMEOUT = 60
MAX_TOKENS = 4096
PROMPT = ('Select the unordered set of tools needed for the request. Never execute tools. '
          'Return exactly one JSON object and no explanation. Submit only displayed IDs: '
          '{"action":"submit_tools","tool_ids":["ID"]}. An empty list is allowed. '
          'Only when search_allowed is true, you may instead request '
          '{"action":"search_tools","query":"search terms"}. All displayed cards remain available.')


def read_table(path, fields):
    with path.open(encoding='utf-8-sig', newline='') as stream:
        reader = csv.DictReader(stream, strict=True)
        if tuple(reader.fieldnames or ()) != fields:
            raise ValueError('Unexpected columns: ' + path.name)
        for row in reader:
            if None in row or None in row.values():
                raise ValueError('Incomplete row: ' + path.name)
            yield {key: value.strip() for key, value in row.items()}


def load_public(root=ROOT):
    """Load the eight requests and assign neutral IDs to the full catalog."""
    catalog = {}
    for row in read_table(root / CATALOG, ('tool_id', 'domain', 'tool_name') + FIELDS):
        source = row['tool_id']
        if source in catalog or source == 'NONE' or not all(v for k, v in row.items() if k != 'real_name'):
            raise ValueError('Invalid catalog row: ' + source)
        catalog[source] = {name: row[name] for name in FIELDS}
    if not catalog:
        raise ValueError('Empty catalog')

    # Assign IDs once so the same card keeps its identity across searches.
    ids = sorted(catalog)
    random.Random(SEED).shuffle(ids)
    mapping = {source: 'T%04d' % i for i, source in enumerate(ids, 1)}
    cards = {mapping[source]: catalog[source] for source in ids}
    queries = {}
    for row in read_table(root / QUESTIONS, ('case_id', 'query')):
        case = row['case_id']
        if case in queries or not row['query']:
            raise ValueError('Invalid question')
        queries[case] = row['query']
    if set(queries) != set(CASES):
        raise ValueError('Expected eight development cases')
    if re.search(r'\b(?:' + '|'.join(map(re.escape, ids)) + r')\b', json.dumps([cards, queries])):
        raise ValueError('Source ID exposed')
    return queries, cards, mapping


def digest(path):
    value = hashlib.sha256()
    with path.open('rb') as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b''):
            value.update(block)
    return value.hexdigest()


def weights():
    """Fingerprint existing model snapshots without downloading missing files."""
    paths = []
    versions = {}
    for name in (retrieval.ENCODER, retrieval.RERANKER):
        folder = ROOT / 'cache' / name.split('/')[-1]
        if not (folder / '.complete').is_file() or not (folder / 'model.safetensors').is_file():
            raise FileNotFoundError('Missing local snapshot: ' + str(folder))
        paths.append(folder)
        versions[name] = {str(p.relative_to(folder)): digest(p) for p in sorted(folder.rglob('*'))
                          if p.suffix in ('.json', '.txt', '.safetensors') and p.is_file()}
    return paths, versions


def mock_vector(text):
    vector = [0] * 64
    for word in rank.tokenize(text):
        vector[sum(word.encode()) % len(vector)] += 1
    return vector


def candidate_tokens(cards, ids):
    return len(rank.tokenize(json.dumps({i: cards[i] for i in ids})))


class Search:
    """Reuse document vectors and query rankings across candidate cuts."""

    def __init__(self, cards, paths):
        self.docs = {i: ' '.join(card.values()) for i, card in cards.items()}
        self.cache = {}
        self.cross = None
        if not paths:
            self.encode = mock_vector
            self.vectors = rank.prepare('B2', self.docs, self.encode)
            return

        os.environ.update(HF_HUB_OFFLINE='1', TRANSFORMERS_OFFLINE='1', HF_HUB_DISABLE_TELEMETRY='1')
        from sentence_transformers import CrossEncoder, SentenceTransformer
        from torch import nn
        options = dict(local_files_only=True, trust_remote_code=False, model_kwargs={'use_safetensors': True})
        encoder = SentenceTransformer(str(paths[0]), **options)
        self.cross = CrossEncoder(str(paths[1]), activation_fn=nn.Identity(), **options)
        self.encode = lambda text: encoder.encode(text, show_progress_bar=False).tolist()
        vectors = encoder.encode(list(self.docs.values()), show_progress_bar=False).tolist()
        self.vectors = dict(zip(self.docs, map(rank.unit, vectors)))

    def ranking(self, method, query):
        key = (method, query)
        if key in self.cache:
            return self.cache[key]
        if method == 'B3':
            result = rank.rrf(self.ranking('B1', query), self.ranking('B2', query))
        elif method == 'B4':
            dense = self.ranking('B2', query)
            pairs = [(query, self.docs[i]) for i, _ in dense[:retrieval.POOL]]
            if self.cross is None:
                scores = [len(set(rank.tokenize(q)) & set(rank.tokenize(d))) for q, d in pairs]
            else:
                scores = self.cross.predict(pairs, show_progress_bar=False).tolist()
            result = retrieval.rerank(dense, scores)
        else:
            result = rank.rank_query(method, query, self.docs, self.vectors, self.encode)
        self.cache[key] = result
        return result

    def select(self, method, query):
        base, rule = retrieval.RULES[method]
        ranking = self.ranking(base, query)
        ids, reason = rank.cut(ranking, rule)
        return ids, reason, ranking


def initial(method, cards):
    """Start B0 with all cards and every search method with none."""
    return dict(method=method, seen=sorted(cards) if method == 'B0' else [], searches=[],
                status='active', attempts=[], turns=[], prediction=None, wall_seconds=0.0)


def can_search(state):
    return (state['method'] != 'B0' and len(state['seen']) < CARD_LIMIT
            and len(state['searches']) < SEARCH_LIMIT)


def messages(query, cards, state):
    """Show only this session's cards, search history and remaining limits."""
    allowed = can_search(state)
    public = dict(request=query, search_allowed=allowed,
                  searches_left=SEARCH_LIMIT-len(state['searches']) if allowed else 0,
                  new_cards_left=CARD_LIMIT-len(state['seen']) if allowed else 0,
                  history=[dict(query=s['query'], returned=s['returned']) for s in state['searches']],
                  cards={i: cards[i] for i in state['seen']})
    return [{'role': 'system', 'content': PROMPT}, {'role': 'user', 'content': json.dumps(public)}]


def unique_object(pairs):
    obj = dict(pairs)
    if len(obj) != len(pairs):
        raise ValueError('Duplicate JSON key')
    return obj


def parse(text, seen, allowed):
    """Accept one permitted search or a submission of visible IDs."""
    obj = json.loads(text, object_pairs_hook=unique_object)
    if not isinstance(obj, dict):
        raise ValueError('Expected an action object')
    if obj.get('action') == 'submit_tools' and set(obj) == {'action', 'tool_ids'}:
        ids = obj['tool_ids']
        if isinstance(ids, list) and all(isinstance(i, str) and i in seen for i in ids):
            return obj
    if allowed and obj.get('action') == 'search_tools' and set(obj) == {'action', 'query'}:
        if isinstance(obj['query'], str) and obj['query'].strip():
            obj['query'].encode('utf-8')
            return obj
    raise ValueError('Invalid action')


def add(state, query, ranked):
    if not can_search(state):
        raise ValueError('Search not allowed')
    seen = set(state['seen'])
    # Apply the remaining quota in rank order, then display in neutral ID order.
    new = [i for i in ranked if i not in seen][:CARD_LIMIT-len(seen)]
    state['seen'] = sorted(seen.union(new))
    state['searches'].append(dict(query=query, returned=sorted(set(ranked) & set(state['seen'])),
                                  new=sorted(new), seen=state['seen']))


def send(model, key, messages):
    body = json.dumps(dict(model=model.split('/')[-1], messages=messages,
                           max_tokens=MAX_TOKENS, temperature=0)).encode()
    try:
        with closing(http.client.HTTPSConnection('dashscope.aliyuncs.com', timeout=TIMEOUT)) as conn:
            conn.request('POST', '/compatible-mode/v1/chat/completions', body,
                         {'Authorization': 'Bearer ' + key, 'Content-Type': 'application/json'})
            response = conn.getresponse()
            data = response.read()
            if response.status != 200:
                context = response.status == 400 and b'context_length_exceeded' in data
                return ('context' if context else response.status), '', None, None
            result = json.loads(data)
            usage = result.get('usage') or {}
            text = result['choices'][0]['message']['content']
            return (200, text if isinstance(text, str) else '', api.token_count(usage.get('prompt_tokens')),
                    api.token_count(usage.get('completion_tokens')))
    except (TimeoutError, ConnectionError, http.client.IncompleteRead):
        return 'temporary', '', None, None
    except (OSError, http.client.HTTPException, ValueError, TypeError, KeyError, IndexError, AttributeError):
        return 'invalid_response', '', None, None


def request(state, calls, model, key, messages, save):
    """Retry transient failures without advancing the search turn."""
    for retry, delay in enumerate((0,) + api.RETRY_DELAYS):
        if calls['requests'] >= MAX_REQUESTS:
            state['status'] = 'call_limit'
            return None
        if delay:
            print('Retry: status {}, wait {}s.'.format(status, delay), flush=True)
            sleep(delay)
        # Persist each attempt before sending so a restart cannot replay a pending call.
        attempt = dict(status='pending', retry=retry,
                       turn=len(state['searches'])+1, candidate_tokens=state.get('current_tokens', 0))
        state['attempts'].append(attempt)
        calls['requests'] += 1
        save()
        start = perf_counter()
        status, text, inputs, outputs = send(model, key, messages)
        attempt.update(status=status, input_tokens=inputs, output_tokens=outputs, seconds=perf_counter()-start)
        if status == 200:
            return text
        if status not in ('temporary', 408, 429) and not (type(status) is int and 500 <= status < 600):
            state['status'] = 'context' if status == 'context' else 'request_error'
            return None
    state['status'] = 'retry_exhausted'
    return None


def mock_reply(messages):
    public = json.loads(messages[1]['content'])
    if public['search_allowed'] and not public['history']:
        return json.dumps(dict(action='search_tools', query=public['request']))
    return json.dumps(dict(action='submit_tools', tool_ids=list(public['cards'])[:2]))


def session(state, query, cards, search, calls, key, save):
    """Run one session until submission, failure or the request limit."""
    while state['status'] == 'active':
        start = perf_counter()
        prompt = messages(query, cards, state)
        state['current_tokens'] = candidate_tokens(cards, state['seen'])
        turn = dict(candidate_tokens=state['current_tokens'], seen=state['seen'],
                    search_allowed=can_search(state))
        state['turns'].append(turn)
        if key is None:
            text = mock_reply(prompt)
        else:
            text = request(state, calls, state['model'], key, prompt, save)
        if text is not None:
            try:
                obj = parse(text, state['seen'], turn['search_allowed'])
            except (ValueError, RecursionError):
                state['status'] = 'protocol_error'
            else:
                turn['action'] = obj['action']
                if obj['action'] == 'submit_tools':
                    state.update(status='submitted', prediction=obj['tool_ids'])
                else:
                    before = perf_counter()
                    try:
                        ids, reason, _ = search.select(state['method'], obj['query'])
                    except (ValueError, RuntimeError, OSError, ArithmeticError):
                        state.update(status='retrieval_error', failed_query=obj['query'])
                    else:
                        add(state, obj['query'], ids)
                        state['searches'][-1].update(fallback=reason, seconds=perf_counter()-before)
        state['wall_seconds'] += perf_counter()-start
        save()


def load_answers(mapping, root=ROOT):
    """Check that the answer groups within each request are disjoint."""
    groups = {case: [] for case in CASES}
    used = {case: set() for case in CASES}
    names = set()
    for row in read_table(root / ANSWERS, ('case_id', 'requirement', 'best', 'acceptable')):
        case, name = row['case_id'], row['requirement']
        if case not in groups or not name or (case, name) in names or not row['best']:
            raise ValueError('Invalid requirement')
        names.add((case, name))
        levels = []
        for field in ('best', 'acceptable'):
            level = set()
            for source in row[field].split():
                if source not in mapping or source in used[case]:
                    raise ValueError('Unknown or conflicting answer: ' + source)
                used[case].add(source)
                level.add(mapping[source])
            levels.append(level)
        groups[case].append(tuple(levels))
    if any(len(g) < 2 for g in groups.values()):
        raise ValueError('Missing Multi requirements')
    return groups


def score(groups, ids):
    """Match at most one ID per requirement, preferring the best tier."""
    selected = set(ids)
    best = acceptable = 0
    for primary, secondary in groups:
        if primary & selected:
            best += 1
        elif secondary & selected:
            acceptable += 1
    # Count duplicates against the original submission, not the matched set.
    extra = len(ids) - best - acceptable
    return dict(best=best, acceptable=acceptable, missed=len(groups)-best-acceptable,
                extra=extra, score=(best-extra)/len(groups))


def coverage(groups, ids):
    counts = score(groups, ids)
    return dict(best_coverage=counts['best']/len(groups), full_best=counts['best'] == len(groups),
                usable_coverage=(len(groups)-counts['missed'])/len(groups), full_usable=not counts['missed'])


def outcome(row, groups):
    """Use the same outcome-style progress labels as the Simple experiments."""
    if row['status'] != 'submitted':
        return 'invalid_output' if row['status'] == 'protocol_error' else 'backend_error'
    value = score(groups, row['prediction'])['score']
    if value == 1:
        return 'correct_set'
    return 'partial_set' if value > 0 else 'wrong_set'


def diagnostics(queries, cards, search, answers):
    """Measure full-query retrieval separately from adaptive searches."""
    rows = []
    for case, query in queries.items():
        groups = answers[case]
        for method in retrieval.RULES:
            ids, fallback, ranking = search.select(method, query)
            positions = {i: pos for pos, (i, _) in enumerate(ranking, 1)}
            ranks = [min(positions[i] for i in a | b) for a, b in groups]
            stats = coverage(groups, ids)
            if method == 'B0' and not stats['full_best']:
                raise ValueError('Full catalog failed coverage check')
            rows.append(dict(case_id=case, method=method, ranking=ranking, cut=len(ids), fallback=fallback,
                             candidate_tokens=candidate_tokens(cards, ids), first_relevant=min(ranks),
                             requirement_ranks=ranks, missed_at_cut=sum(p > len(ids) for p in ranks), **stats))
    return rows


def summarize(rows):
    """Pair valid scores by case and model while retaining failure counts."""
    summary = []
    pairs = []
    values = {}
    for model, method in product(api.MODELS, retrieval.RULES):
        subset = [r for r in rows if r['model'] == model and r['method'] == method]
        valid = {r['case_id']: r['score'] for r in subset if r['score'] is not None}
        values[model, method] = valid
        summary.append(dict(model=model, method=method, planned=len(subset), valid=len(valid),
                            mean_score=mean(valid.values()) if valid else None,
                            outcomes=json.dumps(Counter(r['status'] for r in subset), sort_keys=True)))
    for left, right in combinations(retrieval.RULES, 2):
        for case in CASES:
            differences = {}
            for model in api.MODELS:
                a, b = values[model, left], values[model, right]
                if case in a and case in b:
                    differences[model] = a[case]-b[case]
            pairs.append(dict(case_id=case, left=left, right=right, differences=differences,
                              missing=sorted(set(api.MODELS)-differences.keys()),
                              mean_difference=mean(differences.values()) if differences else None))
    return summary, pairs


def report(folder, mode, rows, requests, queries, cards, mapping, search, answers, answer_hash):
    target = folder / 'report.json'
    if target.exists() and json.loads(target.read_text(encoding='utf-8'))['answer_hash'] != answer_hash:
        raise ValueError('Answers changed; refusing to replace scores')
    for row in rows:
        groups = answers[row['case_id']]
        row.update(coverage(groups, row['seen']))
        row['score'] = None
        if row['status'] == 'submitted':
            row.update(score(groups, row['prediction']))
        row['outcome'] = outcome(row, groups)
        attempts = row['attempts']
        row.update(logical_requests=len(row['turns']), search_count=len(row['searches']),
                   requests=len(attempts), retries=sum(a['retry'] > 0 for a in attempts),
                   search_seconds=sum(s['seconds'] for s in row['searches']),
                   api_seconds=sum(a['seconds'] for a in attempts))
        for name in ('input_tokens', 'output_tokens', 'candidate_tokens'):
            row[name] = sum(a[name] or 0 for a in attempts)
        if mode == 'mock':
            row['candidate_tokens'] = sum(turn['candidate_tokens'] for turn in row['turns'])
        row['unknown_usage'] = sum(a['input_tokens'] is None or a['output_tokens'] is None for a in attempts)
    summary, pairs = summarize(rows) if rows else ([], [])
    result = dict(mode=mode, rows=rows, valid=sum(r['score'] is not None for r in rows),
                  planned=len(rows), outcomes=Counter(r['status'] for r in rows),
                  summary=summary, pairs=pairs, answer_hash=answer_hash, requests=requests,
                  diagnostics=diagnostics(queries, cards, search, answers))
    temp = folder / 'report.tmp'
    temp.write_text(json.dumps(result, indent=2, allow_nan=False), encoding='utf-8')
    temp.replace(target)
    if rows:
        write_csv(folder / 'summary.csv', list(summary[0]), summary)
        fields = ['model', 'method', 'case_id', 'outcome', 'status', 'score', 'best', 'acceptable', 'missed', 'extra',
                  'best_coverage', 'usable_coverage', 'full_best', 'full_usable', 'search_count',
                  'logical_requests', 'requests', 'retries',
                  'candidate_tokens', 'input_tokens', 'output_tokens', 'unknown_usage',
                  'search_seconds', 'api_seconds', 'wall_seconds']
        write_csv(folder / 'rows.csv', fields, [{k: r.get(k) for k in fields} for r in rows])
    return result


def manifest(mode, versions, mapping):
    files = [CATALOG, QUESTIONS, ANSWERS, 'exp6.py', 'utils/baseline_ranking.py',
             'utils/retrieval.py', 'utils/api.py']
    return dict(mode=mode, weights=versions, models=api.MODELS, rules=retrieval.RULES,
                hashes={name: digest(ROOT / name) for name in files}, prompt=PROMPT,
                seed=SEED, mapping=mapping, temperature=0, delays=api.RETRY_DELAYS,
                max_searches=SEARCH_LIMIT, max_cards=CARD_LIMIT)


def checkpoint(db, snapshot):
    """Resume only matching runs with no unresolved requests."""
    # Retain the exclusive SQLite lock across commits, including during transport.
    db.execute('PRAGMA locking_mode=EXCLUSIVE')
    db.execute('BEGIN EXCLUSIVE')
    db.execute('CREATE TABLE IF NOT EXISTS config (snapshot TEXT NOT NULL)')
    db.execute('CREATE TABLE IF NOT EXISTS sessions (job TEXT PRIMARY KEY, data TEXT NOT NULL)')
    previous = db.execute('SELECT snapshot FROM config').fetchone()
    if previous is None:
        db.execute('INSERT INTO config VALUES (?)', (snapshot,))
    elif previous[0] != snapshot:
        raise ValueError('Run configuration changed; choose a new directory')
    db.commit()
    rows = {job: json.loads(data) for job, data in db.execute('SELECT job,data FROM sessions')}
    for row in rows.values():
        if any(a['status'] == 'pending' for a in row['attempts']):
            raise ValueError('Unreconciled pending request; do not replay')
    return rows


def execute(folder, mode, *, key=None, first=1):
    """Prepare retrieval once and run the same case and method order for each model."""
    if mode not in ('mock', 'diagnose', 'live'):
        raise ValueError('Unknown mode')
    if mode == 'live' and not key:
        raise ValueError('Paid run requires an API key')
    if mode != 'live' and key is not None:
        raise ValueError('No live options in offline modes')
    planned = len(api.MODELS) * len(CASES) * len(retrieval.RULES)
    if not 1 <= first <= planned:
        raise ValueError('Invalid starting session')
    started = perf_counter()
    print('Preparing: {} questions, {} models'.format(len(CASES), len(api.MODELS)), flush=True)
    queries, cards, mapping = load_public()
    paths, versions = ([], 'mock') if mode == 'mock' else weights()
    search = Search(cards, paths)
    print('Prepared in {:.2f}s'.format(perf_counter() - started), flush=True)
    if mode != 'diagnose':
        print('Starting at {}/{} (inclusive).'.format(first, planned), flush=True)
    run = manifest(mode, versions, mapping)
    run['first_session'] = first
    snapshot = json.dumps(run, sort_keys=True, indent=2)
    answer_hash = run['hashes'][ANSWERS]
    if digest(ROOT / ANSWERS) != answer_hash:
        raise ValueError('Answers changed before run')
    # Answers are used only for internal outcome labels, never passed to messages().
    answers = load_answers(mapping)
    if folder.exists() and not (folder / 'run.sqlite').exists() and any(folder.iterdir()):
        raise ValueError('Expected a new or existing Exp6 run directory')
    folder.mkdir(parents=True, exist_ok=True)
    print('Output:', folder, flush=True)
    with closing(sqlite3.connect(folder / 'run.sqlite', timeout=0)) as db:
        rows = checkpoint(db, snapshot)
        (folder / 'config.json').write_text(snapshot, encoding='utf-8')
        calls = dict(requests=sum(len(row['attempts']) for row in rows.values()))
        # Retrieval diagnostics need no selector calls.
        models = () if mode == 'diagnose' else api.MODELS
        jobs = product(models, CASES, retrieval.RULES)
        for current, (model, case, method) in enumerate(jobs, 1):
            if current < first:
                continue
            job = '|'.join((model, case, method))
            if job in rows and rows[job]['status'] != 'active':
                continue
            state = rows.setdefault(job, initial(method, cards))
            state.update(model=model, case_id=case)

            def save():
                db.execute('INSERT OR REPLACE INTO sessions VALUES (?,?)', (job, json.dumps(state)))
                db.commit()

            session(state, queries[case], cards, search, calls, key, save)
            state['outcome'] = outcome(state, answers[case])
            save()
            if mode == 'live':
                print('{}/{} {} {} {} {}'.format(
                    current, planned, model, case, method, state['outcome']), flush=True)

        if digest(ROOT / ANSWERS) != answer_hash:
            raise ValueError('Answers changed during run')
        result = report(folder, mode, list(rows.values()), calls['requests'],
                        queries, cards, mapping, search, answers, answer_hash)
        retries = sum(row['retries'] for row in result['rows'])
        stopped = result['outcomes']['call_limit']
        errors = len(rows) - result['valid'] - stopped
        print('Results: {}; calls: {}; retries: {}; errors: {}; sessions: {}; call_limit: {}'.format(
            folder, calls['requests'], retries, errors, len(rows), stopped), flush=True)
        return result


def main(argv=None):
    """Start at a complete session boundary, never halfway through a search history."""
    if argv is None:
        argv = sys.argv[1:]
    if argv:
        raise SystemExit('This experiment accepts no arguments.')

    planned = len(api.MODELS) * len(CASES) * len(retrieval.RULES)
    print('Models:', api.MODELS, 'Planned sessions:', planned, flush=True)
    print('Limits: max requests {}, timeout {}s, max output {} tokens'.format(
        MAX_REQUESTS, TIMEOUT, MAX_TOKENS), flush=True)
    key = api.read_key()
    first = api.read_start(planned)
    folder = ROOT / 'output' / datetime.now().strftime('exp6-%Y%m%d-%H%M%S-%f')
    if folder.exists():
        raise SystemExit('Output directory already exists. Start again.')
    execute(folder, 'live', key=key, first=first)


if __name__ == '__main__':
    main()
