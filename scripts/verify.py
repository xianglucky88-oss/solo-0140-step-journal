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


def batch_calibration():
    import math
    import random
    from tempfile import TemporaryDirectory

    from stepjournal import (
        BatchAccumulator,
        BatchCompletedError,
        BatchDuplicateError,
        BatchGapError,
        BatchIdentityMismatch,
        BatchSession,
        fit_calibration,
    )

    # Exact rank deficiency with small binary-exact integer relations.
    rank_d = 8
    rank_n = 320
    rnd = random.Random(20261208)
    rank_true = [rnd.uniform(-2.0, 2.0) for _ in range(rank_d)]
    rank_x, rank_y = [], []
    for i in range(rank_n):
        x = [float(rnd.randint(-4, 4)) for _ in range(rank_d)]
        x[3] = x[0] + 2.0 * x[1]
        x[7] = x[2]
        rank_x.append(x)
        rank_y.append(sum(rank_true[j] * x[j] for j in range(rank_d)))

    rank_ref = fit_calibration(rank_x, rank_y, feature_dimension=rank_d)
    rank_bounds = [(0, 97), (97, 211), (211, rank_n)]
    max_package = 0
    with TemporaryDirectory() as directory:
        session = BatchSession(directory, 'calibration-rank', rank_d)
        rank_receipt = None
        for number, (start, end) in enumerate(rank_bounds, 1):
            # Reopen the durable job after every confirmation.
            session = BatchSession(directory, 'calibration-rank', rank_d)
            rank_receipt = session.confirm(
                number, rank_x[start:end], rank_y[start:end], final=(end == rank_n)
            )
            max_package = max(max_package, len(rank_receipt.checkpoint))
            restored = BatchAccumulator.from_package(rank_receipt.checkpoint)
            assert restored.progress.confirmed_batches == number
            assert len(rank_receipt.checkpoint) <= 65536
        assert rank_receipt.completed
        rank_model = rank_receipt.model
        assert rank_model.rank == rank_ref.rank == 6
        assert max(abs(a - b) for a, b in zip(rank_model.coefficients, rank_ref.coefficients)) <= 1e-12
        assert abs(rank_model.mse - rank_ref.mse) <= 1e-18
        beta = rank_model.coefficients
        assert abs(beta[3] - beta[0] - 2.0 * beta[1]) < 1e-9
        assert abs(beta[7] - beta[2]) < 1e-9
        rank_rmse = math.sqrt(sum(
            (sum(beta[j] * x[j] for j in range(rank_d)) - y) ** 2
            for x, y in zip(rank_x, rank_y)
        ) / rank_n)
        assert rank_rmse < 1e-9

        # Near-collinear features whose 1e-6 distinction appears only in the
        # final batch.  Use a different partition than the reference call.
        d = 32
        n = 1200
        near_rnd = random.Random(987654321)
        true = [near_rnd.uniform(-1.5, 1.5) for _ in range(d)]
        x_rows, y_rows = [], []
        for i in range(n):
            x = [near_rnd.gauss(0.0, 1.0) for _ in range(d)]
            x[1] = x[0]
            if i == n - 1:
                x[1] += 1e-6
            x_rows.append(x)
            y_rows.append(sum(true[j] * x[j] for j in range(d)))
        reference = fit_calibration(x_rows, y_rows, feature_dimension=d)

        near_bounds = [(0, 300), (300, 600), (600, 900), (900, n)]
        session = BatchSession(directory, 'calibration-near', d)
        final_receipt = None
        for number, (start, end) in enumerate(near_bounds, 1):
            final_receipt = session.confirm(
                number, x_rows[start:end], y_rows[start:end], final=(end == n)
            )
            max_package = max(max_package, len(final_receipt.checkpoint))
        near_model = final_receipt.model
        coefficient_error = max(
            abs(a - b) for a, b in zip(near_model.coefficients, reference.coefficients)
        )
        mse_error = abs(near_model.mse - reference.mse)
        assert near_model.rank == d == reference.rank
        assert coefficient_error <= 1e-10
        assert mse_error <= 1e-18
        assert max_package <= 65536

        # A second, differently grouped delivery through stateless packages.
        package_state = BatchAccumulator('calibration-near-package', d)
        alternate_bounds = [(0, 1), (1, 37), (37, 101), (101, 512), (512, 1200)]
        alternate_model = None
        for number, (start, end) in enumerate(alternate_bounds, 1):
            receipt = package_state.confirm(
                number, x_rows[start:end], y_rows[start:end], final=(end == n)
            )
            package_state = receipt.checkpoint.restore()
            alternate_model = receipt.model
        alternate_error = max(
            abs(a - b) for a, b in zip(alternate_model.coefficients, reference.coefficients)
        )
        assert alternate_error <= 1e-10

        # Protocol failures must leave the accepted progress untouched.
        protocol = BatchSession(directory, 'calibration-protocol', 4)
        protocol_rnd = random.Random(424242)
        tiny_x = [[protocol_rnd.uniform(-1.0, 1.0) for _ in range(4)] for _ in range(20)]
        tiny_y = [sum((j + 1) * row[j] for j in range(4)) for row in tiny_x]
        rejected = []
        for operation, expected in (
            (lambda: protocol.confirm(2, tiny_x[:2], tiny_y[:2]), BatchGapError),
            (lambda: protocol.confirm(1, tiny_x[:2], tiny_y[:2]), None),
            (lambda: protocol.confirm(1, tiny_x[2:4], tiny_y[2:4]), BatchDuplicateError),
            (lambda: protocol.confirm(2, tiny_x[2:4], tiny_y[2:4], job_id='wrong-job'), BatchIdentityMismatch),
            (lambda: protocol.confirm(2, tiny_x[2:4], tiny_y[2:4], feature_dimension=3), BatchIdentityMismatch),
        ):
            try:
                operation()
            except Exception as exc:  # noqa: BLE001 - workflow records the class
                if expected is not None:
                    assert isinstance(exc, expected), (type(exc), expected)
                rejected.append(type(exc).__name__)
            else:
                if expected is not None:
                    raise AssertionError(f'expected {expected.__name__}')
        assert protocol.next_number == 2
        receipt = protocol.confirm(2, tiny_x[2:6], tiny_y[2:6], final=True)
        assert receipt.completed and receipt.model.rank == 4
        try:
            protocol.confirm(3, tiny_x[6:8], tiny_y[6:8])
        except BatchCompletedError:
            rejected.append('BatchCompletedError')
        else:
            raise AssertionError('post-final batch was accepted')

    return {
        'rank_deficient_rank': rank_model.rank,
        'near_correlated_rank': near_model.rank,
        'maximum_recovery_package_bytes': max_package,
        'package_limit_bytes': 65536,
        'restarted_batches': len(rank_bounds),
        'coefficient_abs_error_vs_full_reference': coefficient_error,
        'mse_abs_error_vs_full_reference': mse_error,
        'alternate_partition_coefficient_error': alternate_error,
        'rank_nullspace_max_error': max(
            abs(beta[3] - beta[0] - 2.0 * beta[1]), abs(beta[7] - beta[2])
        ),
        'rank_rmse': rank_rmse,
        'rejected_operations': rejected,
        'terminal_mse': near_model.mse,
    }


WORKFLOWS = {'update': update, 'resume': resume, 'recover': recover, 'retain': retain, 'trace': trace}
WORKFLOWS.update(chain=checkpoint_chain, fork=independent_branch, compact=compact_checkpoint,
                 competing=competing_writers, checksum=corrupt_delta, batch=batch_calibration)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description='Check recovery and journal durability with isolated checkpoint stores')
    parser.add_argument('workflow', nargs='?', default='all', choices=['all', *WORKFLOWS])
    selected = parser.parse_args().workflow
    names = tuple(WORKFLOWS) if selected == 'all' else (selected,)
    outcomes = {name: WORKFLOWS[name]() for name in names}
    print(json.dumps(dict(python=platform.python_version(), system=platform.system(),
                          machine=platform.machine(), workflows=outcomes), indent=2))
