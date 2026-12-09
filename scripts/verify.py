import argparse
import json
import platform
from unittest import TestCase

from dataclasses import asdict
from pathlib import Path
from tempfile import TemporaryDirectory
from stepjournal import CheckpointStore, Dataset, LineageStore, TrainingConfig, TrainingRun, UnavailableCheckpoint
from stepjournal.fixtures import regression_data
from stepjournal.json_codec import encode


def update():
    run = TrainingRun(regression_data())
    before = run.advance(0)
    old_weights = run.state.weights
    partial = run.advance(2)
    assert run.state.weights == old_weights and partial.pending_examples == 6
    after = run.advance(28)
    assert after.updates == 10 and after.pending_examples == 0 and after.mse < before.mse / 4
    return {'initial_mse': before.mse, 'final_mse': after.mse, 'updates': after.updates, 'pending_examples_before_update': 6}


def resume():
    data, config = regression_data(), TrainingConfig()
    continuous = TrainingRun(data, config)
    continuous.advance(30)
    interrupted = TrainingRun(data, config)
    interrupted.advance(5)
    saved_state = interrupted.state
    with TemporaryDirectory() as directory:
        store = CheckpointStore(directory)
        store.save(interrupted)
        recovered = store.load()
        restored = TrainingRun.resume(data, config, recovered.snapshot)
        assert restored.state == saved_state and restored.state.pending.examples == 6
        restored.advance(25)
        assert encode(restored.snapshot()) == encode(continuous.snapshot())
        with TestCase().assertRaises(ValueError):
            TrainingRun.resume(data, TrainingConfig(seed=23), recovered.snapshot)
        other_data = Dataset(tuple(reversed(data.samples)))
        with TestCase().assertRaises(ValueError):
            TrainingRun.resume(other_data, config, recovered.snapshot)
    return {'resumed_at': recovered.sequence, 'final': asdict(restored.advance(0)), 'identical_snapshot': True}


def recover():
    data, config = regression_data(), TrainingConfig()
    run = TrainingRun(data, config)
    continuous = TrainingRun(data, config)
    continuous.advance(19)
    with TemporaryDirectory() as directory:
        store = CheckpointStore(directory)
        run.advance(4)
        first = store.save(run)
        run.advance(3)
        broken = store.save(run)
        raw = broken.read_bytes()
        broken.write_bytes(raw.replace(b'"batches":7', b'"batches":8', 1))
        (Path(directory) / '.pending-interrupted').write_bytes(raw[:24])
        recovered = store.load(lambda payload: TrainingRun.resume(data, config, payload))
        assert recovered.sequence == 4 and recovered.skipped[0][0] == 7
        restored = TrainingRun.resume(data, config, recovered.snapshot)
        restored.advance(15)
        assert encode(restored.snapshot()) == encode(continuous.snapshot())
        first.write_bytes(b'corrupt')
        with TestCase().assertRaises(UnavailableCheckpoint) as error:
            store.load()
        assert len(error.exception.skipped) == 2
        return {'fallback': recovered.sequence, 'skipped': recovered.skipped, 'bitwise_equal_after_replay': True}


def retain():
    run = TrainingRun(regression_data())
    with TemporaryDirectory() as directory:
        store = CheckpointStore(directory, keep=2)
        paths = []
        for _ in range(4):
            run.advance(1)
            paths.append(store.save(run))
        with TestCase().assertRaises(ValueError):
            store.save(run)
        assert not any(path.exists() for path in paths[:2]) and all(path.exists() for path in paths[2:])
        assert store.load().sequence == 4
        return {'retained': [path.name for path in paths if path.exists()], 'duplicate_rejected': True}


def trace():
    data, config = regression_data(), TrainingConfig()
    original = TrainingRun(data, config)
    progress = original.advance(4)
    restored = TrainingRun.resume(data, config, original.snapshot())
    assert progress.epoch == 1 and progress.offset == 3 and original.order == restored.order
    for _ in range(12):
        assert original.advance(1) == restored.advance(1)
        assert original.order == restored.order
    bad = restored.snapshot()
    bad['cursor']['indices'] = [0] * len(data.samples)
    with TestCase().assertRaises(ValueError):
        TrainingRun.resume(data, config, bad)
    return {'crossed_epoch': progress.epoch, 'verified_batches_after_restart': 12, 'invalid_cursor_rejected': True}


def lineage_fixture(directory, depth=1):
    from stepjournal import LineageStore

    data, config = regression_data(), TrainingConfig()
    store = LineageStore(Path(directory) / 'revisions.sqlite3', max_delta_depth=depth)
    run = TrainingRun(data, config)
    run.advance(4)
    initial = store.record('main', run, expected=None)
    run.advance(1)
    incremental = store.record('main', run, expected=initial)
    return store, data, config, run, initial, incremental


def checkpoint_chain():
    with TemporaryDirectory() as directory:
        store, data, config, run, initial, incremental = lineage_fixture(directory)
        assert store.resume('main', data, config).snapshot() == run.snapshot()
        assert run.state.pending.examples > 0
        assert store.record('main', run, expected=incremental) == incremental
        run.advance(1)
        final = store.record('main', run, expected=incremental)
        assert store.resume('main', data, config, revision=incremental).state.batches == 5
        chain = store.history('main')
        assert [(row['revision'], row['kind']) for row in chain] == [(final, 'full'), (incremental, 'delta'), (initial, 'full')]
        return {'revisions': chain, 'depth_limit': 1}


def independent_branch():
    with TemporaryDirectory() as directory:
        store, data, config, run, initial, incremental = lineage_fixture(directory)
        assert store.fork('main', 'comparison', revision=initial) == initial
        forked = store.resume('comparison', data, config)
        forked.advance(10)
        child = store.record('comparison', forked, expected=initial)
        assert store.head('main') == incremental
        with TestCase().assertRaises(ValueError):
            store.resume('comparison', data, config, revision=incremental)
        continuous = TrainingRun(data, config)
        continuous.advance(14)
        assert store.resume('comparison', data, config).snapshot() == continuous.snapshot()
        return {'parent': initial, 'main': incremental, 'comparison': child}


def compact_checkpoint():
    with TemporaryDirectory() as directory:
        store, data, config, run, _, rev = lineage_fixture(directory, depth=4)
        store.fork('main', 'branch')
        run.advance(1)
        child = store.record('branch', run, expected=rev)
        before = store.resume('branch', data, config).snapshot()
        assert store.materialize('main') == 1
        assert store.materialize('main') == 0
        assert store.head('branch') == child and store.resume('branch', data, config).snapshot() == before
        return {'materialized': rev, 'dependent_revision': child}


def competing_writers():
    from concurrent.futures import ThreadPoolExecutor
    from threading import Barrier
    from stepjournal import HeadChanged, LineageStore

    with TemporaryDirectory() as directory:
        store, data, config, _, _, expected = lineage_fixture(directory)
        barrier = Barrier(2, timeout=5)

        def attempt(count):
            writer = LineageStore(store.path)
            run = writer.resume('main', data, config)
            run.advance(count)
            barrier.wait()
            try:
                return writer.record('main', run, expected=expected)
            except HeadChanged:
                return None

        with ThreadPoolExecutor(max_workers=2) as workers:
            results = list(workers.map(attempt, (1, 2)))
        assert results.count(None) == 1 and store.head('main') in results
        assert len(store.history('main')) == 3
        return {'accepted': 1, 'stale': 1, 'head': store.head('main')}


def corrupt_delta():
    import sqlite3
    from contextlib import closing
    from stepjournal import InvalidLineage

    with TemporaryDirectory() as directory:
        store, data, config, _, initial, incremental = lineage_fixture(directory)
        assert store.history('main')[0]['kind'] == 'delta'
        with closing(sqlite3.connect(store.path)) as db, db:
            db.execute('UPDATE training_revision SET digest=? WHERE revision=?', ('corrupt', incremental))
        with TestCase().assertRaises(InvalidLineage):
            store.resume('main', data, config)
        assert store.resume('main', data, config, revision=initial).state.batches == 4
        return {'bad_revision': incremental, 'intact_ancestor': initial}


def _slim_oracle_minimum(graph, max_reads, protected):
    """Independent exhaustive minimum over history/original/materialized forms."""
    from itertools import product

    revs = sorted(graph.nodes)

    def options(rev):
        node = graph.nodes[rev]
        return ('history', 'original') if node.kind == 'full' else (
            'history', 'original', 'materialized')

    def recover(forms, target):
        reads = deltas = 0
        cur = target
        while cur is not None:
            node = graph.nodes[cur]
            form = forms[cur]
            if form == 'history':
                return None
            reads += 1
            if form == 'materialized' or node.kind == 'full':
                return reads, deltas
            deltas += 1
            cur = node.parent
        return None

    best = None
    for choice in product(*(options(rev) for rev in revs)):
        forms = dict(zip(revs, choice, strict=True))
        legal = True
        for target in protected:
            got = recover(forms, target)
            if got is None or got[0] > max_reads:
                legal = False
                break
        if not legal:
            continue
        for rev, node in graph.nodes.items():
            if node.kind != 'delta' or forms[rev] != 'original':
                continue
            got = recover(forms, rev)
            if got is None or got[1] > graph.depth_limit:
                legal = False
                break
        if not legal:
            continue
        contents = {}
        for rev, form in forms.items():
            if form == 'history':
                continue
            node = graph.nodes[rev]
            raw = node.payload if form == 'original' else node.full_payload
            contents[raw] = True
        total = sum(len(raw) for raw in contents)
        best = total if best is None else min(best, total)
    return best


def slim_library_workflow():
    from stepjournal import RevisionNotResumable
    from stepjournal.slimming_plan import load_library_graph

    with TemporaryDirectory() as directory:
        data, config = regression_data(), TrainingConfig()
        store = LineageStore(Path(directory) / 'slim.sqlite3', max_delta_depth=4)
        run = TrainingRun(data, config)
        run.advance(4)
        first = store.record('main', run, expected=None)
        run.advance(1)
        middle = store.record('main', run, expected=first)
        run.advance(1)
        head_main = store.record('main', run, expected=middle)
        store.fork('main', 'experiment', revision=middle)
        forked = store.resume('experiment', data, config)
        forked.advance(1)
        head_branch = store.record('experiment', forked, expected=middle)

        graph = load_library_graph(store)
        assert len(graph.nodes) <= 12
        budget = 2
        result = store.slim(max_reads=budget, required=[middle])
        plan = result.plan
        slim = result.store
        assert plan.optimal
        oracle = _slim_oracle_minimum(graph, budget, plan.protected)
        assert plan.payload_bytes == oracle, (plan.payload_bytes, oracle)

        main_report = slim.resume_report('main', data, config)
        branch_report = slim.resume_report('experiment', data, config)
        middle_report = slim.resume_report('main', data, config, revision=middle)
        assert main_report.within_limit and branch_report.within_limit and middle_report.within_limit
        assert main_report.reads == plan.read_counts[head_main]
        assert branch_report.reads == plan.read_counts[head_branch]
        assert middle_report.reads == plan.read_counts[middle]

        continuous = TrainingRun(data, config)
        continuous.advance(6)
        assert main_report.run.snapshot() == continuous.snapshot()
        assert branch_report.run.snapshot() == continuous.snapshot()
        assert middle_report.run.snapshot() == store.resume(
            'main', data, config, revision=middle).snapshot()

        dropped = list(plan.history_only)
        assert dropped, 'the optimum drops at least one history-only payload'
        for revision in dropped:
            with TestCase().assertRaises(RevisionNotResumable):
                slim.resume('main', data, config, revision=revision)

        # The source library and its original full/delta artifacts stay readable.
        assert store.resume('main', data, config).snapshot() == continuous.snapshot()
        assert store.history('main')[0]['revision'] == head_main

        accounting = slim.library_bytes()
        assert accounting['payload_bytes'] == plan.payload_bytes
        assert accounting['distinct_portions'] >= 1
        shared = [portion for portion in plan.portions if len(portion.revisions) > 1]
        assert any(set(portion.revisions) == {head_main, head_branch} or
                   set(portion.revisions) >= {head_branch} for portion in shared)

        # Metadata for every version remains queryable after slimming.
        assert list(slim.versions()) == sorted(graph.nodes)
        assert all(slim.revision_info(rev)['digest'] == graph.nodes[rev].digest
                   for rev in graph.nodes)

        return {
            'versions': len(graph.nodes),
            'read_limit': budget,
            'required': [middle],
            'protected': list(plan.protected),
            'forms': {str(rev): form for rev, form in sorted(plan.forms.items())},
            'read_counts': {str(rev): count for rev, count in sorted(plan.read_counts.items())},
            'payload_bytes': plan.payload_bytes,
            'oracle_minimum_bytes': oracle,
            'per_revision_bytes': plan.per_revision_bytes,
            'shared_saved_bytes': plan.shared_saved_bytes,
            'distinct_portions': accounting['distinct_portions'],
            'history_only': list(plan.history_only),
            'actual_main_reads': main_report.reads,
            'actual_branch_reads': branch_report.reads,
            'resume_exact': True,
            'source_still_readable': True,
        }


WORKFLOWS = {'update': update, 'resume': resume, 'recover': recover, 'retain': retain, 'trace': trace}
WORKFLOWS.update(chain=checkpoint_chain, fork=independent_branch, compact=compact_checkpoint,
                 competing=competing_writers, checksum=corrupt_delta, slim=slim_library_workflow)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description='Check recovery and journal durability with isolated checkpoint stores')
    parser.add_argument('workflow', nargs='?', default='all', choices=['all', *WORKFLOWS])
    selected = parser.parse_args().workflow
    names = tuple(WORKFLOWS) if selected == 'all' else (selected,)
    outcomes = {name: WORKFLOWS[name]() for name in names}
    print(json.dumps(dict(python=platform.python_version(), system=platform.system(),
                          machine=platform.machine(), workflows=outcomes), indent=2))
