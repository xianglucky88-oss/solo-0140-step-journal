import argparse
import json
import platform
from unittest import TestCase

from dataclasses import asdict
from pathlib import Path
from tempfile import TemporaryDirectory
from stepjournal import CheckpointStore, CommitRecord, Dataset, ReplacementResult, Sample, TrainingArchive, TrainingConfig, TrainingRun, UnavailableCheckpoint
from stepjournal.fixtures import regression_data
from stepjournal.json_codec import encode
from stepjournal.replay import apply_cancellation, apply_replacement, initial_state, replacement_pattern
from stepjournal.update import process_batch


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


def _streamed_dataset(base_rows, config, commits):
    """Run the deterministic sampler to learn which dataset positions each commit consumes."""
    run = TrainingRun(Dataset(base_rows), config)
    grouped, current = [], []
    for _ in range(commits * config.accumulation):
        run.advance(1)
        current.append(run.last_batch_indices)
        if run.state.pending.batches == 0:
            grouped.append(current)
            current = []
    assert len(grouped) == commits
    return grouped


def _ground_truth(base_rows, config, grouped, target, replacement):
    """An independent reference replay that swaps exactly one commit's sample stream."""
    width = len(base_rows[0].features)
    state = initial_state(width)
    for position, groups in enumerate(grouped):
        if position != target:
            for group in groups:
                state = process_batch(state, [base_rows[i] for i in group], config)
        elif not replacement:
            state = apply_cancellation(state, width)
        else:
            window_sizes = [len(group) for group in groups]
            if len(replacement) != sum(window_sizes):
                from stepjournal.journal import WindowRecord

                window = WindowRecord(tuple(tuple(base_rows[i] for i in group) for group in groups))
                window_sizes = replacement_pattern(window, len(replacement), config.batch_size)
            state = apply_replacement(state, tuple(replacement), window_sizes, config)
    return state


def _archive_rows(count=9, seed=11):
    coordinates = [(float(k), float(count - k)) for k in range(count)]
    return tuple(Sample((x, y), 2 * x - 0.4 * y + 0.5) for x, y in coordinates), TrainingConfig(
        seed=seed, batch_size=3, accumulation=3)


def seal_workflow():
    """Seal completed commits and an unfinished window; reopen and resume fully offline."""
    rows, config = _archive_rows()
    data = Dataset(rows)
    continuous = TrainingRun(data, config)
    continuous.advance(9)
    partial = TrainingRun(data, config)
    partial.advance(8)  # two full commits plus two mini-batches of an unfinished window
    assert partial.journal.commit_count == 2 and len(partial.journal.active) == 2
    archive = TrainingArchive.seal(partial)
    assert archive.commit_count == 2 and isinstance(archive.commits[0], CommitRecord)
    assert archive.original_result().commit == 1
    with TemporaryDirectory() as directory:
        path = archive.write(Path(directory) / 'training.archive.json')
        reopened = TrainingArchive.open(path)
        assert reopened.config == config and reopened.width == data.width
        resumed = reopened.resume()  # no original dataset available at this point
        assert resumed.journal.commit_count == 2 and len(resumed.journal.active) == 2
        assert resumed.state == partial.state and resumed.order == partial.order
        finished = TrainingRun.resume(data, config, reopened.document()['body']['snapshot'])
        finished.advance(1)
        assert finished.state.weights == continuous.state.weights
        assert finished.state.velocity == continuous.state.velocity
        # re-sealing the continued run yields the same queries as sealing the continuous run
        late, fresh = TrainingArchive.seal(finished), TrainingArchive.seal(continuous)
        probe = tuple(Sample((0.1 * k, -0.2 * k), 0.3 * k) for k in range(1, 10))
        assert late.replace(1, probe) == fresh.replace(1, probe)
    return {'commits': archive.commit_count, 'active_mini_batches': len(partial.journal.active),
            'offline_resume': True, 'continued_query_matches_continuous': True}


def replace_workflow():
    """Replacement queries match an independent same-configuration replay and stay side-effect free."""
    rows, config = _archive_rows()
    data = Dataset(rows)
    run = TrainingRun(data, config)
    run.advance(9)  # three disjoint-in-time commits
    archive = TrainingArchive.seal(run)
    grouped = _streamed_dataset(rows, config, archive.commit_count)
    baseline = archive.original_result()
    with TestCase().assertRaises(ValueError):
        archive.replace(archive.commit_count, ())  # the unfinished/never-committed window is not a target
    for target in range(archive.commit_count):
        equal_count = tuple(Sample((0.05 * k, -0.1 * k), 0.2 * k)
                            for k in range(1, archive.commits[target].sample_count + 1))
        different_count = tuple(Sample((1.0, 0.0), float(k)) for k in range(4))
        for replacement in (equal_count, different_count, ()):
            expected = _ground_truth(rows, config, grouped, target, replacement)
            observed = archive.replace(target, replacement)
            assert isinstance(observed, ReplacementResult)
            assert observed.weights == expected.weights[:-1]
            assert observed.intercept == expected.weights[-1]
            assert observed.momentum == expected.velocity
            assert observed.cancelled == (not replacement)
        # the original window samples must reproduce the original final state exactly
        original = archive.replace(target, archive.commits[target].samples)
        assert (original.weights, original.intercept, original.momentum) == (
            baseline.weights, baseline.intercept, baseline.momentum)
    # cancelling the last commit returns the state immediately before it
    pre_last = _ground_truth(rows, config, grouped, archive.commit_count - 1, ())
    cancelled_last = archive.replace(archive.commit_count - 1, ())
    assert (cancelled_last.weights, cancelled_last.intercept, cancelled_last.momentum) == (
        pre_last.weights[:-1], pre_last.weights[-1], pre_last.velocity)
    # query order is irrelevant and the archive's recorded final state never moves
    scheme_a = archive.replace(0, tuple(Sample((0.0, 0.0), float(k)) for k in range(2)))
    scheme_b = archive.replace(2, ())
    scheme_c = archive.replace(1, tuple(Sample((1.0, 1.0), 0.5) for _ in range(5)))
    again = (archive.replace(0, tuple(Sample((0.0, 0.0), float(k)) for k in range(2))),
             archive.replace(2, ()), archive.replace(1, tuple(Sample((1.0, 1.0), 0.5) for _ in range(5))))
    assert again == (scheme_a, scheme_b, scheme_c)
    assert archive.original_result() == baseline
    wrong_width = (Sample((1.0,), 0.2),)
    with TestCase().assertRaises(ValueError):
        archive.replace(0, wrong_width)
    return {'commits': archive.commit_count, 'schemes_checked': 3, 'order_independent': True,
            'final_state_immutable': True, 'last_cancel_matches_pre_commit': True}


def reopen_workflow():
    """Archives persist offline, detect damage and answer every scheme identically after reopening."""
    rows, config = _archive_rows()
    run = TrainingRun(Dataset(rows), config)
    run.advance(9)
    archive = TrainingArchive.seal(run)
    schemes = [(0, ()), (1, tuple(Sample((0.2 * k, -k), 0.1 * k) for k in range(1, 7))),
               (2, tuple(Sample((1.0, -1.0), 0.9) for _ in range(2)))]
    before = tuple(archive.document() for _ in range(1))
    expected = tuple(archive.replace(commit, samples).document() for commit, samples in schemes)
    with TemporaryDirectory() as directory:
        path = archive.write(Path(directory) / 'sealed.archive.json')
        reopened = TrainingArchive.open(path)
        observed = tuple(reopened.replace(commit, samples).document() for commit, samples in schemes)
        assert observed == expected
        raw = path.read_bytes()
        tampered = Path(directory) / 'tampered.archive.json'
        tampered.write_bytes(raw.replace(b'"seed":11', b'"seed":12', 1))
        with TestCase().assertRaises(ValueError):
            TrainingArchive.open(tampered)
    assert archive.document() == before[0]
    return {'persisted_schemes': len(schemes), 'reopen_identical': True, 'tamper_rejected': True}


WORKFLOWS = {'update': update, 'resume': resume, 'recover': recover, 'retain': retain, 'trace': trace}
WORKFLOWS.update(chain=checkpoint_chain, fork=independent_branch, compact=compact_checkpoint,
                 competing=competing_writers, checksum=corrupt_delta,
                 seal=seal_workflow, replace=replace_workflow, reopen=reopen_workflow)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description='Check recovery and journal durability with isolated checkpoint stores')
    parser.add_argument('workflow', nargs='?', default='all', choices=['all', *WORKFLOWS])
    selected = parser.parse_args().workflow
    names = tuple(WORKFLOWS) if selected == 'all' else (selected,)
    outcomes = {name: WORKFLOWS[name]() for name in names}
    print(json.dumps(dict(python=platform.python_version(), system=platform.system(),
                          machine=platform.machine(), workflows=outcomes), indent=2))
