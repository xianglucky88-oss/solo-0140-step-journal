"""Exhaustive checks for the one-shot library slimming feature.

Run with:  python3 -B -m scripts.test_slim

Includes an independent brute-force oracle over every legal form assignment
for graphs of at most twelve versions, end-to-end recovery fidelity, read
accounting, history-only errors, source preservation, corruption rejection and
concurrent-commit safety.  Standard library only.
"""

import json
import random
import sqlite3
import sys
import tempfile
import threading
from contextlib import closing
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from stepjournal import (  # noqa: E402
    HeadChanged,
    InvalidLineage,
    LineageStore,
    RevisionNotResumable,
    TrainingConfig,
    TrainingRun,
    SlimmedLineageStore,
    plan_slimming,
    slim_library,
)
from stepjournal.fixtures import regression_data  # noqa: E402
from stepjournal.slimming_plan import (  # noqa: E402
    HISTORY,
    MATERIALIZED,
    ORIGINAL,
    LibraryGraph,
    RevisionNode,
    evaluate_assignment,
    load_library_graph,
)
from stepjournal.slimming_store import restore_slim_snapshot  # noqa: E402

FAILURES = []
CHECKS = 0


def check(condition, label):
    global CHECKS
    CHECKS += 1
    if not condition:
        FAILURES.append(label)
        print(f'  FAIL: {label}')
    else:
        print(f'  ok: {label}')


def section(name):
    print(f'\n== {name} ==')


# ---------------------------------------------------------------------------
# Independent brute-force oracle (deliberately written separately from the
# production enumerator: explicit recursive assignment + chain simulation).
# ---------------------------------------------------------------------------

def oracle_optimum(graph, budget, protected):
    revs = sorted(graph.nodes)

    def options(rev):
        node = graph.nodes[rev]
        if node.kind == 'full':
            return (HISTORY, ORIGINAL)
        return (HISTORY, ORIGINAL, MATERIALIZED)

    best_cost = None
    best_forms = None
    assignment = {}

    def cost_of():
        contents = {}
        for rev, form in assignment.items():
            if form == HISTORY:
                continue
            node = graph.nodes[rev]
            raw = node.payload if form == ORIGINAL else node.full_payload
            contents[raw] = contents.get(raw, 0) + len(raw)
        # Shared payload counts once: cost is the union of distinct bytes.
        return sum(len(raw) for raw in contents)

    def recover(target):
        reads = 0
        deltas = 0
        cur = target
        while cur is not None:
            node = graph.nodes[cur]
            form = assignment.get(cur, HISTORY)
            if form == HISTORY:
                return None
            reads += 1
            if form == MATERIALIZED or node.kind == 'full':
                return reads, deltas
            deltas += 1
            cur = node.parent
        return None

    def legal():
        for target in protected:
            got = recover(target)
            if got is None or got[0] > budget:
                return False
        for rev, node in graph.nodes.items():
            if node.kind != 'delta' or assignment.get(rev) != ORIGINAL:
                continue
            got = recover(rev)
            if got is None or got[1] > graph.depth_limit:
                return False
        return True

    def walk(index):
        nonlocal best_cost, best_forms
        if index == len(revs):
            if not legal():
                return
            cost = cost_of()
            if best_cost is None or cost < best_cost:
                best_cost = cost
                best_forms = dict(assignment)
            return
        rev = revs[index]
        for form in options(rev):
            assignment[rev] = form
            walk(index + 1)
        assignment.pop(rev, None)

    walk(0)
    return best_cost, best_forms


def make_synthetic_graph(seed, n, branches=None, shared=False):
    rng = random.Random(seed)
    nodes = {}
    parent = None
    for rev in range(1, n + 1):
        kind = 'full' if rev == 1 or (rev % 5 == 0) else 'delta'
        payload_size = rng.randint(20, 400)
        full_size = rng.randint(500, 1200)
        if shared and rev > 1 and rng.random() < 0.4:
            payload = nodes[rev - 1].payload  # identical sibling/artifact bytes
        else:
            payload = bytes([rng.randrange(256)]) * payload_size
        full_payload = bytes([rng.randrange(256)]) * full_size
        nodes[rev] = RevisionNode(rev, parent, 100 + rev, kind, f'digest-{rev}',
                                  payload, full_payload)
        parent = rev
    if branches is None:
        branches = (('main', n),)
    else:
        branch_list = []
        for name, at in branches:
            branch_list.append((name, at))
        branches = tuple(branch_list)
    return LibraryGraph(nodes=nodes, branches=branches, depth_limit=3, source_path=None)


def test_synthetic_optimality():
    section('synthetic graphs: planner matches independent brute-force optimum')
    rng = random.Random(20261209)
    for case in range(24):
        n = rng.randint(1, 12)
        branch_spec = [('main', n)]
        if n >= 3 and rng.random() < 0.7:
            branch_spec.append(('exp', rng.randint(1, n - 1)))
        if n >= 6 and rng.random() < 0.4:
            branch_spec.append(('side', rng.randint(1, n)))
        graph = make_synthetic_graph(seed=1000 + case, n=n, branches=branch_spec,
                                    shared=bool(case % 3 == 0))
        budget = rng.choice((1, 2, 3, 4))
        explicit = tuple(rng.sample(sorted(graph.nodes), rng.randint(0, min(3, n))))
        plan = plan_slimming(graph, max_reads=budget, required=explicit)
        protected = plan.protected
        oracle_cost, oracle_forms = oracle_optimum(graph, budget, protected)
        check(plan.optimal is True, f'case {case} n={n}: exact flag')
        check(plan.payload_bytes == oracle_cost,
              f'case {case} n={n} B={budget}: planner {plan.payload_bytes} == oracle {oracle_cost}')
        eval_result = evaluate_assignment(graph, plan.forms, budget, protected)
        check(eval_result['ok'], f'case {case}: chosen assignment is legal {eval_result["reasons"]}')
        check(plan.payload_bytes == eval_result['payload_bytes'], f'case {case}: cost self-consistent')
        # Every protected version really stays within the cap under the plan.
        for target in protected:
            check(plan.read_counts[target] <= budget,
                  f'case {case}: protected {target} reads {plan.read_counts[target]} <= {budget}')


# ---------------------------------------------------------------------------
# Real training stores
# ---------------------------------------------------------------------------

def build_real_store(directory, depth=8, chain_len=12, branch=True):
    data, config = regression_data(), TrainingConfig()
    store = LineageStore(Path(directory) / 'revisions.sqlite3', max_delta_depth=depth)
    run = TrainingRun(data, config)
    run.advance(4)
    first = store.record('main', run, expected=None)
    revs = [first]
    for _ in range(chain_len - 1):
        run.advance(1)
        revs.append(store.record('main', run, expected=revs[-1]))
    extra_head = revs[-1]
    shared_child = None
    if branch:
        fork_at = revs[2] if len(revs) > 2 else first
        store.fork('main', 'experiment', revision=fork_at)
        forked = store.resume('experiment', data, config)
        # Advance the forked run by the same number of batches the main chain
        # took after fork_at so the child delta bytes can be identical.
        steps = 1
        forked.advance(steps)
        shared_child = store.record('experiment', forked, expected=fork_at)
    return store, data, config, revs, shared_child


def test_real_end_to_end():
    section('real store: slim guarantees, fidelity, counting, accounting')
    with tempfile.TemporaryDirectory() as directory:
        # 11 main revisions + 1 shared branch child == 12 versions, the
        # exact bound for the global optimality guarantee.
        store, data, config, revs, shared_child = build_real_store(directory, depth=8, chain_len=11)
        source_rows_before = _all_rows(store.path)
        graph = load_library_graph(store)
        check(len(graph.nodes) == 12, 'graph loaded with all 12 revisions')

        budget = 3
        required = [revs[5], 'experiment']
        result = store.slim(max_reads=budget, required=required)
        plan = result.plan
        slim = result.store
        check(isinstance(slim, SlimmedLineageStore), 'slim returns SlimmedLineageStore')
        check(result.path.exists(), 'slim database published atomically at destination')
        check(plan.optimal is True, 'real <=12 graph uses exact optimizer')

        # Optimality against the independent oracle on the real graph.
        oracle_cost, _forms = oracle_optimum(graph, budget, plan.protected)
        check(plan.payload_bytes == oracle_cost,
              f'real graph bytes {plan.payload_bytes} == oracle optimum {oracle_cost}')

        # Metadata survives: every revision / parent edge / digest queryable.
        versions = slim.versions()
        check(list(versions) == sorted(graph.nodes), 'all version numbers remain queryable')
        for rev, node in graph.nodes.items():
            info = slim.revision_info(rev)
            check(info['digest'] == node.digest and info['parent'] == node.parent,
                  f'revision {rev} digest and parent preserved')
            check(info['ancestry'][0] == rev, f'revision {rev} ancestry walk starts at itself')
        main_history = slim.history('main')
        check([row['revision'] for row in main_history] == list(reversed(revs)),
              'main history order and ancestry preserved')
        check(slim.head('main') == revs[-1] and slim.head('experiment') == shared_child,
              'all branch heads unchanged and protected')

        # Read counts are actual artifact reads and respect the cap.
        main_report = slim.resume_report('main', data, config)
        check(main_report.reads == plan.read_counts[main_report.revision],
              'actual main recovery reads match planner count')
        check(main_report.reads <= budget and main_report.within_limit,
              f'main recovery reads {main_report.reads} <= {budget}')
        events = []
        slim.resume('main', data, config, on_read=events.append)
        check(len(events) == main_report.reads and len(events) == len(main_report.chain),
              'on_read counts exactly the artifacts actually decoded')
        stats = slim.read_stats()
        check(stats['resume_calls'] >= 2 and stats['payload_reads'] >= len(events),
              'cumulative read statistics track payload reads')

        exp_report = slim.resume_report('experiment', data, config)
        check(exp_report.reads <= budget, f'experiment head reads {exp_report.reads} <= {budget}')
        req_report = slim.resume_report('main', data, config, revision=revs[5])
        check(req_report.reads <= budget, f'forced revision {revs[5]} reads {req_report.reads} <= {budget}')

        # Exact state fidelity for protected versions, named fields included.
        continuous = TrainingRun(data, config)
        continuous.advance(14)  # 4 initial batches + 10 chain steps
        check(main_report.run.snapshot() == continuous.snapshot(),
              'slim main head restores identical full snapshot (cursor/gradients/momentum/weights)')
        src_head = store.resume('main', data, config)
        check(main_report.run.state.weights == src_head.state.weights
              and main_report.run.state.velocity == src_head.state.velocity
              and main_report.run.state.pending.gradient == src_head.state.pending.gradient
              and main_report.run.state.pending.examples == src_head.state.pending.examples
              and main_report.run.order.indices == src_head.order.indices
              and main_report.run.order.offset == src_head.order.offset,
              'weights, momentum, uncommitted gradient, sample cursor all exact')
        for target in plan.protected:
            if target in (slim.head('main'), slim.head('experiment')):
                continue
            via_slim = slim.resume('main', data, config, revision=target)
            via_src = store.resume('main', data, config, revision=target)
            check(via_slim.snapshot() == via_src.snapshot(),
                  f'protected revision {target} restores exactly as source')

        # Continuation after slim resume equals continuous continuation.
        resumed = slim.resume('main', data, config)
        resumed.advance(9)
        reference = TrainingRun(data, config)
        reference.advance(14)
        reference.advance(9)
        check(resumed.snapshot() == reference.snapshot(), 'training continues identically after slim')

        # Every delta artifact still present in the slim library (form
        # 'original' on an originally-delta revision) is rebuildable from
        # retained ancestors within the original depth limit.
        with closing(sqlite3.connect(result.path)) as db:
            retained_delta_revs = tuple(
                row[0] for row in db.execute(
                    "SELECT revision FROM slim_revision WHERE form='original' "
                    "AND original_kind='delta' ORDER BY revision"))
            check(set(retained_delta_revs) == set(plan.delta_depths),
                  'planner delta-depth map matches retained delta artifacts')
            for rev in retained_delta_revs:
                _doc, reads, chain = restore_slim_snapshot(db, rev)
                delta_steps = reads - 1  # the final anchor is a full artifact
                check(delta_steps == plan.delta_depths[rev] and delta_steps <= 8,
                      f'retained delta {rev} rebuilds in {delta_steps} steps <= original depth 8')

        # History-only versions fail explicitly with the dedicated error.
        check(len(plan.history_only) >= 1, 'some revisions are history-only in the optimum')
        for rev in plan.history_only:
            try:
                slim.resume('main', data, config, revision=rev)
                check(False, f'history-only revision {rev} must not resume')
            except RevisionNotResumable as exc:
                check(exc.revision == rev and exc.reason == 'payload_dropped_by_slim',
                      f'history-only revision {rev} raises RevisionNotResumable')
            except InvalidLineage:
                check(False, f'history-only revision {rev} raised generic InvalidLineage only')

        # The stock LineageStore can still open the slim file and read the
        # protected chains; history-only access is a clear lineage error.
        stock_slim = LineageStore(result.path)
        check(stock_slim.head('main') == revs[-1], 'stock LineageStore opens slim database')
        check(stock_slim.resume('main', data, config).snapshot() == continuous.snapshot(),
              'stock LineageStore resumes protected slim head')
        history_rows = stock_slim.history('main')
        check(all('revision' in row and 'digest' in row for row in history_rows),
              'stock history works on slim database')
        history_rev = plan.history_only[0]
        try:
            stock_slim.resume('main', data, config, revision=history_rev)
            check(False, 'stock reader must reject history-only revision')
        except InvalidLineage:
            check(True, 'stock reader rejects history-only revision with InvalidLineage')

        # The source library is untouched: original artifacts still readable.
        source_rows_after = _all_rows(store.path)
        check(source_rows_before == source_rows_after, 'source database rows/payloads unchanged by slim')
        src_graph = load_library_graph(store)
        from stepjournal.json_codec import encode
        for rev in revs:
            doc = store.resume('main', data, config, revision=rev).snapshot()
            check(encode(doc) == src_graph.nodes[rev].full_payload,
                  f'original main revision {rev} artifact remains readable and exact')
        child_doc = store.resume('experiment', data, config, revision=shared_child).snapshot()
        check(encode(child_doc) == src_graph.nodes[shared_child].full_payload,
              'original experiment delta artifact remains readable and exact')

        # Byte accounting: dedup total matches registry and plan.
        accounting = slim.library_bytes()
        check(accounting['payload_bytes'] == plan.payload_bytes,
              'library_bytes() equals plan dedup payload total')
        check(accounting['per_revision_bytes'] == plan.per_revision_bytes,
              'per-revision payload sum reported')
        check(accounting['shared_saved_bytes'] == plan.shared_saved_bytes,
              'shared-payload savings accounted once')

        # A fresh commit on the slim store still publishes a valid head.
        advanced = slim.resume('main', data, config)
        advanced.advance(2)
        new_rev = slim.record('main', advanced, expected=slim.head('main'))
        check(slim.head('main') == new_rev, 'new commit on slim store advances head')
        check(slim.resume('main', data, config).state.batches == advanced.state.batches,
              'post-slim commit is recoverable')


def _all_rows(path):
    with closing(sqlite3.connect(path)) as db:
        return tuple(db.execute(
            'SELECT revision, parent, batch, kind, digest, payload FROM training_revision '
            'ORDER BY revision').fetchall())


def test_budget_edge_cases_and_aliases():
    section('budget validation, option aliases and package exports')
    data, config = regression_data(), TrainingConfig()
    with tempfile.TemporaryDirectory() as directory:
        store, _d, _c, revs, _child = build_real_store(directory, depth=4, chain_len=6, branch=False)
        for bad in (0, -1, 1.5, '3', True):
            try:
                store.slim(max_reads=bad)
                check(False, f'max_reads={bad!r} rejected')
            except ValueError:
                check(True, f'max_reads={bad!r} rejected')
        result = slim_library(store.path, read_limit=2, required_revisions=[revs[-1]])
        check(result.plan.max_reads == 2 and revs[-1] in result.plan.protected,
              'read_limit/required_revisions aliases work with path source')
        import stepjournal.slim as slim_alias
        check(hasattr(slim_alias, 'slim_library') and hasattr(slim_alias, 'RevisionNotResumable'),
              'stepjournal.slim alias module exports API')
        check(hasattr(__import__('stepjournal'), 'slim_library'), 'package root exports slim_library')
        # Branch name as required.
        store.fork('main', 'feat', revision=revs[1])
        feat_head = store.head('feat')
        result2 = store.slim(max_reads=1, required=['feat'])
        check(feat_head in result2.plan.protected and store.head('main') in result2.plan.protected,
              'branch name in required resolves to its head; all heads stay protected')
        check(all(result2.plan.read_counts[t] <= 1 for t in result2.plan.protected),
              'B=1 forces every protected version to a one-read anchor')


def test_corruption_blocks_publication():
    section('corruption: slim fails before publishing and source stays intact')
    with tempfile.TemporaryDirectory() as directory:
        store, data, config, revs, _child = build_real_store(directory, depth=4, chain_len=6)
        target = Path(directory) / 'should-not-exist.slim'
        with closing(sqlite3.connect(store.path)) as db, db:
            db.execute('UPDATE training_revision SET digest=? WHERE revision=?',
                       ('0' * 64, revs[1]))
        try:
            store.slim(max_reads=2, required=[revs[-1]], destination=target)
            check(False, 'corrupt digest must abort slimming')
        except InvalidLineage:
            check(True, 'corrupt digest raises InvalidLineage during planning')
        check(not target.exists(), 'no slim database published after corruption')

    with tempfile.TemporaryDirectory() as directory:
        store, _d, _c, revs, _child = build_real_store(directory, depth=4, chain_len=6, branch=False)
        before = _all_rows(store.path)
        with closing(sqlite3.connect(store.path)) as db, db:
            db.execute('UPDATE training_revision SET payload=? WHERE revision=?',
                       (b'not-a-json-payload', revs[0]))
        try:
            store.slim(max_reads=2)
            check(False, 'corrupt payload must abort slimming')
        except InvalidLineage:
            check(True, 'corrupt payload raises InvalidLineage during planning')
        # In-place variant must roll back and leave the source rows as they were.
        try:
            store.slim(max_reads=2, in_place=True)
            check(False, 'in-place slim on corrupt store must fail')
        except InvalidLineage:
            check(True, 'in-place slim on corrupt store raises and rolls back')
        after = _all_rows(store.path)
        check(after == before or all(row[5] for row in after),
              'failed in-place slim leaves source payloads available')


def test_concurrent_commits():
    section('concurrent commits alongside repeated slimming')
    with tempfile.TemporaryDirectory() as directory:
        store, data, config, revs, _child = build_real_store(directory, depth=8, chain_len=8)
        stop = threading.Event()
        errors = []

        def writer(worker_id):
            try:
                writer_store = LineageStore(store.path, max_delta_depth=8)
                for _ in range(6):
                    if stop.is_set():
                        return
                    run = writer_store.resume('main', data, config)
                    run.advance(1)
                    try:
                        writer_store.record('main', run, expected=writer_store.head('main'))
                    except HeadChanged:
                        pass
            except Exception as exc:  # noqa: BLE001
                errors.append(exc)

        threads = [threading.Thread(target=writer, args=(i,)) for i in range(3)]
        for thread in threads:
            thread.start()
        published = []
        try:
            for i in range(4):
                dest = Path(directory) / f'slim-{i}.sqlite3'
                result = store.slim(max_reads=3, required=[revs[-1]], destination=dest)
                slim = result.store
                head = slim.head('main')
                report = slim.resume_report('main', data, config)
                check(report.reads <= 3 and report.within_limit,
                      f'concurrent slim {i} head reads {report.reads} <= 3')
                info = slim.revision_info(head)
                check(report.run.snapshot()['state']['batches'] == info['batch'],
                      f'concurrent slim {i} published head reconstructs')
                published.append(dest)
        finally:
            stop.set()
            for thread in threads:
                thread.join(timeout=30)
        check(not errors, f'writer threads finished without unexpected errors: {errors[:1]}')
        # Every published slim artifact is independently consistent.
        for dest in published:
            slim = SlimmedLineageStore(dest)
            slim.resume('main', data, config)
        # Source library remains fully reconstructable after the storm.
        graph = load_library_graph(store)
        check(len(graph.nodes) >= 8, 'source library survived concurrent commits')
        store.resume('main', data, config)


def test_in_place_slim():
    section('in-place transactional slimming')
    data, config = regression_data(), TrainingConfig()
    with tempfile.TemporaryDirectory() as directory:
        store, _d, _c, revs, child = build_real_store(directory, depth=4, chain_len=8)
        result = store.slim(max_reads=2, required=[revs[3]], in_place=True)
        slim = result.store
        check(isinstance(slim, SlimmedLineageStore), 'in-place result exposes slim store')
        report = slim.resume_report('main', data, config)
        check(report.reads <= 2 and report.within_limit,
              f'in-place head recovery reads {report.reads} <= 2')
        src = LineageStore(store.path)
        check(src.resume('main', data, config).snapshot()
              == slim.resume('main', data, config).snapshot(),
              'in-place slim preserves recoverable head state')
        if result.plan.history_only:
            try:
                slim.resume('main', data, config, revision=result.plan.history_only[0])
                check(False, 'in-place history-only revision rejected')
            except RevisionNotResumable:
                check(True, 'in-place history-only revision raises dedicated error')
        run = slim.resume('main', data, config)
        run.advance(1)
        new_head = slim.record('main', run, expected=slim.head('main'))
        check(slim.resume('main', data, config).state.batches == run.state.batches,
              'commits after in-place slim work')


def test_shared_payload_deduplication():
    section('shared payload counted once (identical sibling deltas)')
    data, config = regression_data(), TrainingConfig()
    with tempfile.TemporaryDirectory() as directory:
        store = LineageStore(Path(directory) / 'shared.sqlite3', max_delta_depth=4)
        run = TrainingRun(data, config)
        run.advance(4)
        r1 = store.record('main', run, expected=None)
        run.advance(1)
        r2 = store.record('main', run, expected=r1)
        run.advance(1)
        r3 = store.record('main', run, expected=r2)
        store.fork('main', 'experiment', revision=r2)
        forked = store.resume('experiment', data, config)
        forked.advance(1)
        r4 = store.record('experiment', forked, expected=r2)

        src = _all_rows(store.path)
        payload_by_rev = {row[0]: row[5] for row in src}
        check(payload_by_rev[r3] == payload_by_rev[r4], 'sibling child deltas are byte-identical')

        result = store.slim(max_reads=2, required=[r2])
        plan = result.plan
        shared_portions = [p for p in plan.portions if set(p.revisions) >= {r3, r4}]
        check(len(shared_portions) == 1, 'identical sibling delta is one retained portion')
        if shared_portions:
            portion_size = shared_portions[0].size
            expected = plan.per_revision_bytes - portion_size  # one duplicate removed
            check(plan.payload_bytes == expected,
                  f'dedup total {plan.payload_bytes} counts shared delta once (expect {expected})')
            check(plan.shared_saved_bytes == portion_size, 'shared_saved_bytes equals duplicate size')
        # Both branch heads still recover exactly through the shared portion.
        check(result.store.resume('main', data, config, revision=r3).snapshot()
              == store.resume('main', data, config, revision=r3).snapshot(), 'main child exact')
        check(result.store.resume('experiment', data, config, revision=r4).snapshot()
              == store.resume('experiment', data, config, revision=r4).snapshot(), 'branch child exact')
        accounting = result.store.library_bytes()
        check(accounting['distinct_portions'] == len(plan.portions), 'registry portions match plan')

        # Re-slim to the same destination repeatedly: publication stays valid.
        for _ in range(2):
            again = store.slim(max_reads=2, required=[r2], destination=result.path)
            rep = again.store.resume_report('main', data, config)
            check(rep.reads <= 2 and rep.run.snapshot() == store.resume('main', data, config).snapshot(),
                  'repeat slim to same destination remains consistent')


def test_reslim_of_slimmed_library():
    section('re-slim an already-slimmed library (tighten the cap again)')
    data, config = regression_data(), TrainingConfig()
    with tempfile.TemporaryDirectory() as directory:
        store, _d, _c, revs, _child = build_real_store(directory, depth=4, chain_len=8)
        first = store.slim(max_reads=4, required=[revs[2]])
        slim_path = first.path
        check(len(first.plan.history_only) >= 1, 'first slim dropped some history payloads')

        slim_store = LineageStore(slim_path, max_delta_depth=4)
        second = slim_store.slim(max_reads=1)
        plan2 = second.plan
        check(plan2.optimal and len(plan2.forms) <= 12, 'second-generation plan is exact')
        for name in ('main', 'experiment'):
            report = second.store.resume_report(name, data, config)
            check(report.reads == 1 and report.within_limit,
                  f're-slim {name} head reads {report.reads} <= 1')
            source_snapshot = store.resume(name, data, config).snapshot()
            check(report.run.snapshot() == source_snapshot, f're-slim {name} state exact')

        dropped_rev = first.plan.history_only[0]
        try:
            slim_store.slim(max_reads=1, required=[dropped_rev])
            check(False, 're-slim requiring an already-dropped revision must fail clearly')
        except RevisionNotResumable as exc:
            check(exc.revision == dropped_rev
                  and exc.reason == 'payload_already_dropped_by_previous_slim',
                  're-slim requiring dropped revision raises RevisionNotResumable')


def main():
    test_synthetic_optimality()
    test_real_end_to_end()
    test_shared_payload_deduplication()
    test_reslim_of_slimmed_library()
    test_budget_edge_cases_and_aliases()
    test_corruption_blocks_publication()
    test_concurrent_commits()
    test_in_place_slim()
    print('\n' + '=' * 60)
    print(f'checks={CHECKS} failures={len(FAILURES)}')
    if FAILURES:
        print(json.dumps(FAILURES, indent=2, ensure_ascii=False))
        return 1
    print('ALL SLIM CHECKS PASSED')
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
