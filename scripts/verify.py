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
from stepjournal.sparse import SparseConfig, SparseDataset, SparseSample, SparseTrainingRun, feature_target
from stepjournal.sparse_reference import reference_update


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


def sparse_fixture(dimension=10**8):
    """A wide sparse dataset that reuses only a handful of coordinates."""
    coordinates = ((-1, 1), (0, 1), (1, 0), (2, -1), (0, -1), (-2, 0), (1, 1))
    rows = [SparseSample({i: float(x), i + 3: float(y)}, 2 * x - 0.4 * y + 0.5) for i, (x, y) in enumerate(coordinates)]
    return SparseDataset(rows, dimension=dimension), SparseConfig(seed=19, batch_size=3, accumulation=3,
                                                                 learning_rate=0.04, l1=0.05)


def sparse_reference(rows, dimension, config, batches):
    """Dense-vector reference replay with the same shuffle and window schedule."""
    from random import Random

    generator = Random(config.seed)
    order = list(range(len(rows)))
    generator.shuffle(order)
    weights = [0.0] * dimension + [0.0]
    pending = [0.0] * (dimension + 1)
    position = window = examples = 0
    committed = []
    for _ in range(batches):
        if position == len(order):
            order = list(range(len(rows)))
            generator.shuffle(order)
            position = 0
        end = min(position + config.batch_size, len(order))
        batch = order[position:end]
        position = end
        window += 1
        examples += len(batch)
        for index in batch:
            entries, target = feature_target(rows[index])
            residual = weights[-1] + sum(weights[j] * x for j, x in entries) - target
            for j, x in entries:
                pending[j] += residual * x
            pending[-1] += residual
        if window == config.accumulation:
            weights = reference_update(weights, pending, examples, config)
            committed.append((list(weights), position, window))
            pending = [0.0] * (dimension + 1)
            window = examples = 0
    return weights


def sparse_update():
    dimension = 64
    rows = [SparseSample({i % 5: (i % 3) - 1.0, (i + 2) % 7: (i % 2) - 0.5}, (i % 4) - 1.5) for i in range(19)]
    data, config = SparseDataset(rows, dimension=dimension), SparseConfig(seed=5, batch_size=3, accumulation=3,
                                                                         learning_rate=0.03, l1=0.02)
    run = SparseTrainingRun(data, config)
    before = run.advance(0)
    old = run.effective_weights
    partial = run.advance(2)
    assert run.effective_weights == old and partial.pending_examples == 6
    after = run.advance(19)
    reference = sparse_reference(rows, dimension, config, after.batches)
    weights = run.effective_weights
    error = max([abs(reference[j] - weights.get(j, 0.0)) for j in range(dimension)]
                + [abs(reference[-1] - run.weights.intercept)])
    assert error <= 1e-9
    assert after.mse < before.mse
    return {'pending_examples_before_update': 6, 'updates': after.updates, 'dense_reference_max_abs_error': error}


def sparse_resume():
    data, config = sparse_fixture()
    continuous = SparseTrainingRun(data, config)
    continuous.advance(23)
    interrupted = SparseTrainingRun(data, config)
    interrupted.advance(4)
    with TemporaryDirectory() as directory:
        store = CheckpointStore(directory)
        store.save(interrupted)  # window still open: 1 committed, 1 pending batch
        assert interrupted.state.pending.batches == 1 and interrupted.state.pending.examples
        recovered = store.load()
        restored = SparseTrainingRun.resume(data, config, recovered.snapshot)
        assert restored.state == interrupted.state
        restored.advance(19)
        assert encode(restored.snapshot()) == encode(continuous.snapshot())
        assert all(abs(restored.predict(row) - continuous.predict(row)) <= 1e-9 for row in data.samples)
        with TestCase().assertRaises(ValueError):
            SparseTrainingRun.resume(data, SparseConfig(l1=0.06), recovered.snapshot)
    return {'resumed_at': recovered.sequence, 'identical_snapshot': True, 'mid_window': True}


def sparse_dormant():
    from stepjournal.sparse_data import SparseWeights
    from stepjournal.sparse_optimizer import l1_step

    config = SparseConfig(learning_rate=0.01, l1=0.005)
    # Coordinate 4 is trained, then has no derivative for a whole commit while
    # its weight is below the shrink threshold: it must latch at exactly zero.
    weights = SparseWeights({4: 0.003}, intercept=1.0, dimension=10**8)
    weights = l1_step(weights, {4: 0.0}, 1, config)
    assert 4 not in weights and weights.intercept == 1.0
    # Reusing it later only reflects deltas from commits completed after it
    # went dormant; the old value is not resurrected.
    weights = l1_step(weights, {4: -1.0}, 1, config)
    assert abs(weights[4] - 0.005) <= 1e-12
    # The intercept is never shrunk and dormant coordinates it touches stay zero.
    assert weights.intercept == 1.0
    return {'dormant_coordinate': 4, 'weight_after_reuse': weights[4], 'intercept': weights.intercept,
            'l1_strength': config.l1}


def sparse_renumbering():
    from stepjournal.sparse_identities import sparse_data_identity

    def build(offset, dimension):
        rows = [SparseSample({offset + i: 2.0, offset + i + 5: -1.0}, 1.0) for i in range(6)]
        return SparseDataset(rows, dimension=dimension)

    low = SparseTrainingRun(build(100, 10**8), SparseConfig(seed=1))
    high = SparseTrainingRun(build(5000, 10**8), SparseConfig(seed=1))
    low.advance(8)
    high.advance(8)
    shifted = {index - 4900: value for index, value in high.effective_weights.items()}
    assert low.effective_weights == shifted and low.weights.intercept == high.weights.intercept
    assert sparse_data_identity(build(100, 10**8)) != sparse_data_identity(build(5000, 10**8))
    return {'renumbered_weights_match': True, 'identity_distinguishes_coordinates': True}


def sparse_footprint():
    import tracemalloc

    def build(dimension):
        rows = [SparseSample({i % 12: float(i + 1)}, float(i % 3)) for i in range(30)]
        return SparseDataset(rows, dimension=dimension)

    sizes = {}
    checkpoints = {}
    for dimension in (10**2, 10**6, 10**8):
        data, config = build(dimension), SparseConfig(l1=0.01)
        tracemalloc.start()
        run = SparseTrainingRun(data, config)
        run.advance(6)
        with TemporaryDirectory() as directory:
            store = CheckpointStore(directory)
            path = store.save(run)
            checkpoints[dimension] = path.stat().st_size
            restored = SparseTrainingRun.resume(data, config, store.load().snapshot)
            restored.advance(6)
        _, peak = tracemalloc.get_traced_memory()
        tracemalloc.stop()
        sizes[dimension] = peak
    assert max(sizes.values()) / min(sizes.values()) < 1.5, sizes
    assert max(checkpoints.values()) < 24 * 1024
    return {'peak_bytes': sizes, 'checkpoint_bytes': checkpoints}


WORKFLOWS = {'update': update, 'resume': resume, 'recover': recover, 'retain': retain, 'trace': trace}
WORKFLOWS.update(chain=checkpoint_chain, fork=independent_branch, compact=compact_checkpoint,
                 competing=competing_writers, checksum=corrupt_delta,
                 sparse_update=sparse_update, sparse_resume=sparse_resume, sparse_dormant=sparse_dormant,
                 sparse_renumbering=sparse_renumbering, sparse_footprint=sparse_footprint)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description='Check recovery and journal durability with isolated checkpoint stores')
    parser.add_argument('workflow', nargs='?', default='all', choices=['all', *WORKFLOWS])
    selected = parser.parse_args().workflow
    names = tuple(WORKFLOWS) if selected == 'all' else (selected,)
    outcomes = {name: WORKFLOWS[name]() for name in names}
    print(json.dumps(dict(python=platform.python_version(), system=platform.system(),
                          machine=platform.machine(), workflows=outcomes), indent=2))
