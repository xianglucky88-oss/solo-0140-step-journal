import argparse
import json
import platform
from unittest import TestCase

from dataclasses import asdict
from pathlib import Path
from tempfile import TemporaryDirectory
from stepjournal import CheckpointStore, Dataset, TrainingConfig, TrainingRun, UnavailableCheckpoint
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


WORKFLOWS = {'update': update, 'resume': resume, 'recover': recover, 'retain': retain, 'trace': trace}
WORKFLOWS.update(chain=checkpoint_chain, fork=independent_branch, compact=compact_checkpoint,
                 competing=competing_writers, checksum=corrupt_delta)


def _private_setup():
    from stepjournal import PrivacyConfig, TrainingConfig
    from stepjournal.fixtures import private_regression_data

    return private_regression_data(), TrainingConfig(), PrivacyConfig(
        clip_norm=1.5, noise_scale=0.7, denominator=4, seed=123)


def private_update():
    from math import sqrt
    from stepjournal import PrivateTrainingRun
    from stepjournal.gradient import gradient
    from stepjournal.optimizer import momentum_step
    from stepjournal.privacy import clip_gradient
    from stepjournal.random_source import seeded

    data, config, privacy = _private_setup()
    run = PrivateTrainingRun(data, config, privacy)
    run.advance(3)
    assert run.state.updates == 1 and run.state.pending.batches == 0

    # Recompute the window independently at the window-start parameters.
    rng = seeded(config.seed)
    indices = list(range(len(data.samples)))
    rng.shuffle(indices)
    window_indices = indices[:config.accumulation * config.batch_size]
    origin = (0.0,) * (data.width + 1)
    totals = {}
    for index in window_indices:
        row = data.samples[index]
        values = gradient(origin, [row])
        bucket = totals.setdefault(row.subject, [0.0] * len(origin))
        for coordinate in range(len(origin)):
            bucket[coordinate] += values[coordinate]
    clipped = {name: clip_gradient(tuple(values), privacy.clip_norm) for name, values in totals.items()}
    noise = seeded(privacy.seed)
    derivative = tuple(
        (sum(clipped[name][coordinate] for name in clipped) + noise.gauss(0.0, privacy.noise_scale))
        / privacy.denominator for coordinate in range(len(origin)))
    weights, velocity = momentum_step(origin, origin, derivative, 1, config)
    assert weights == run.state.weights and velocity == run.state.velocity

    # Vectors within the norm keep their exact values; the intercept participates.
    assert clip_gradient((0.3, -0.4, 0.0), 1.0) == (0.3, -0.4, 0.0)
    assert clip_gradient((0.0, 0.0, 3.0), 1.0) == (0.0, 0.0, 1.0)

    # A short final micro-batch is counted by its actual number of samples.
    run.advance(1)
    assert run.state.pending.batches == 1 and run.state.pending.examples == 1
    progress = run.summary()
    assert not set(progress.__dataclass_fields__) & {'mse', 'loss', 'gradient', 'noise'}
    return {'updates': progress.updates, 'window_batches': progress.window_batches,
            'short_batch_examples': progress.pending_examples, 'subjects_in_open_window': progress.subjects,
            'clipped_release_matches_reference': True, 'public_fields': sorted(progress.__dataclass_fields__)}


def private_resume():
    from stepjournal import PrivateTrainingRun
    from stepjournal.json_codec import encode

    data, config, privacy = _private_setup()
    continuous = PrivateTrainingRun(data, config, privacy)
    continuous.advance(7)

    interrupted = PrivateTrainingRun(data, config, privacy)
    interrupted.advance(4)
    snapshot = interrupted.snapshot()
    assert snapshot['privacy'] == privacy.identity() and 'private_random' in snapshot
    restored = PrivateTrainingRun.resume(data, config, privacy, snapshot)
    restored.advance(3)
    assert encode(restored.snapshot()) == encode(continuous.snapshot())

    changed = dict(snapshot)
    changed['privacy'] = dict(privacy.identity(), seed=privacy.seed + 1)
    with TestCase().assertRaises(ValueError):
        PrivateTrainingRun.resume(data, config, privacy, changed)
    return {'windows': restored.state.updates, 'bitwise_equal_after_resume': True,
            'privacy_identity_change_rejected': True, 'progress': asdict(restored.summary())}


def private_budget():
    from pathlib import Path
    from stepjournal import BudgetRejected, HeadChanged, LineageStore, PrivateTrainingRun, RequestReused

    data, config, privacy = _private_setup()
    with TemporaryDirectory() as directory:
        store = LineageStore(Path(directory) / 'private.sqlite3')
        store.create_budget('shared', 2)
        run = PrivateTrainingRun(data, config, privacy)
        run.advance(3)

        partial = PrivateTrainingRun(data, config, privacy)
        partial.advance(1)
        with TestCase().assertRaises(BudgetRejected):
            store.release('main', partial, expected=None, pool='shared', request_id='before-window')
        assert store.head('main') is None

        first = store.release('main', run, expected=None, pool='shared', request_id='release-1')
        assert first.remaining == 1 and store.budget_balance('shared') == 1
        assert store.budget_pool('main') == 'shared'
        assert store.release('main', run, expected=None, pool='shared', request_id='release-1') == first

        with TestCase().assertRaises(BudgetRejected):
            store.record('main', run, expected=first.revision)

        run.advance(3)
        second = store.release('main', run, expected=first.revision, pool='shared', request_id='release-2')
        assert second.remaining == 0 and store.budget_balance('shared') == 0

        run.advance(3)
        head_before = store.head('main')
        with TestCase().assertRaises(BudgetRejected):
            store.release('main', run, expected=second.revision, pool='shared', request_id='release-3')
        assert store.head('main') == head_before
        with TestCase().assertRaises(RequestReused):
            store.release('main', run, expected=second.revision, pool='shared', request_id='release-1')
        with TestCase().assertRaises(HeadChanged):
            store.release('main', run, expected=second.revision + 99, pool='shared', request_id='stale')

        reopened = LineageStore(Path(directory) / 'private.sqlite3')
        assert reopened.budget_balance('shared') == 0
        assert reopened.release_receipt('release-1') == first
        return {'pool': first.pool, 'charged_windows': [first.window, second.window],
                'remaining_after_restart': reopened.budget_balance('shared'),
                'receipt_survives_restart': True, 'rejected_head_unchanged': True}


def private_fork():
    from concurrent.futures import ThreadPoolExecutor
    from pathlib import Path
    from threading import Barrier
    from stepjournal import BudgetRejected, LineageStore, PrivateTrainingRun
    from stepjournal.json_codec import encode

    data, config, privacy = _private_setup()
    with TemporaryDirectory() as directory:
        path = Path(directory) / 'fork.sqlite3'
        store = LineageStore(path)
        store.create_budget('shared', 2)
        run = PrivateTrainingRun(data, config, privacy)
        run.advance(3)
        base = store.release('main', run, expected=None, pool='shared', request_id='main-1')
        store.fork('main', 'a', revision=base.revision)
        store.fork('main', 'b', revision=base.revision)
        assert store.budget_balance('shared') == 1

        # A branch opened from an older checkpoint spends the pool's current balance.
        branch = store.resume('a', data, config)
        branch.advance(3)
        receipt = store.release('a', branch, expected=base.revision, pool='shared', request_id='a-1')
        assert receipt.remaining == 0 and store.budget_pool('a') == 'shared'
        assert store.head('main') == base.revision

        # Resuming a trusted private checkpoint then continuing equals continuous training.
        continuous = PrivateTrainingRun(data, config, privacy)
        continuous.advance(6)
        resumed = store.resume('main', data, config)
        resumed.advance(3)
        assert encode(resumed.snapshot()) == encode(continuous.snapshot())

        # Refill one unit, then fork two fresh branches that race for the last unit.
        assert store.refill_budget('shared', 1) == 1
        store.fork('a', 'c', revision=receipt.revision)
        race_c = store.resume('c', data, config)
        race_c.advance(3)
        race_b = store.resume('b', data, config)
        race_b.advance(3)
        expected_c, expected_b = store.head('c'), store.head('b')
        barrier = Barrier(2, timeout=10)

        def contend(branch, worker, expected, request_id):
            writer = LineageStore(path)
            barrier.wait()
            try:
                return writer.release(branch, worker, expected=expected,
                                      pool='shared', request_id=request_id)
            except BudgetRejected:
                return None

        with ThreadPoolExecutor(max_workers=2) as workers:
            outcomes = list(workers.map(contend, ('c', 'b'), (race_c, race_b),
                                        (expected_c, expected_b), ('race-c', 'race-b')))
        assert len([item for item in outcomes if item is not None]) == 1
        assert outcomes.count(None) == 1
        rejected = 'b' if outcomes[0] is not None else 'c'
        assert store.head(rejected) == (expected_b if rejected == 'b' else expected_c)
        assert store.budget_balance('shared') == 0
        return {'fork_revision': base.revision, 'shared_pool': store.budget_pool('a'),
                'concurrent_successes': 1, 'concurrent_rejections': 1,
                'rejected_branch_head': store.head(rejected),
                'resume_equals_continuous': True}


WORKFLOWS.update(private_update=private_update, private_resume=private_resume,
                 private_budget=private_budget, private_fork=private_fork)



if __name__ == '__main__':
    parser = argparse.ArgumentParser(description='Check recovery and journal durability with isolated checkpoint stores')
    parser.add_argument('workflow', nargs='?', default='all', choices=['all', *WORKFLOWS])
    selected = parser.parse_args().workflow
    names = tuple(WORKFLOWS) if selected == 'all' else (selected,)
    outcomes = {name: WORKFLOWS[name]() for name in names}
    print(json.dumps(dict(python=platform.python_version(), system=platform.system(),
                          machine=platform.machine(), workflows=outcomes), indent=2))
