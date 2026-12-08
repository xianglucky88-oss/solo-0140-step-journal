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


def mixed_precision():
    import struct
    from stepjournal import MixedPrecisionConfig
    from stepjournal.halffloat import round_float32, to_half

    def half(value):
        try:
            return struct.unpack('e', struct.pack('e', float(value)))[0]
        except (OverflowError, ValueError):
            value = float(value)
            return float('nan') if value != value else (float('inf') if value > 0 else float('-inf'))

    data = regression_data()

    # 1. Half-link rounding and binary32 accumulation/commit trajectory, no overflow.
    mp = MixedPrecisionConfig(initial_scale=8, minimum_scale=1, maximum_scale=1024, growth_interval=2)
    config = TrainingConfig(mixed_precision=mp)
    run = TrainingRun(data, config)
    run.advance(config.accumulation)
    assert run.mixed.commits == 1 and run.mixed.scale == 8 and run.mixed.successes == 1

    # Recompute the committed window independently from the public sample order and weights.
    rows = [data.samples[i] for i in run.order.indices]  # first window consumed the full epoch order
    start_weights = [0.0] * (data.width + 1)
    window = [0.0] * (data.width + 1)
    examples = 0
    for begin in range(0, config.batch_size * config.accumulation, config.batch_size):
        batch = rows[begin:begin + config.batch_size]
        derivative = _regression_gradient(start_weights, batch)
        for i, value in enumerate(derivative):
            linked = half(value * 8.0)
            assert linked == to_half(value * 8.0)
            window[i] = struct.unpack('f', struct.pack('f', window[i] + linked))[0]
        examples += len(batch)
    reference_velocity = tuple(
        struct.unpack('f', struct.pack('f', config.momentum * 0.0 +
                                       struct.unpack('f', struct.pack('f', total / 8.0))[0] / examples))[0]
        for total in window
    )
    reference_weights = tuple(
        struct.unpack('f', struct.pack('f', 0.0 - struct.unpack('f', struct.pack('f', config.learning_rate * v))[0]))[0]
        for v in reference_velocity
    )
    assert run.state.velocity == reference_velocity and run.state.weights == reference_weights
    for value in run.state.weights + run.state.velocity:
        assert value == round_float32(value)

    # 2. Growth applies to the next window only after the interval of consecutive commits.
    run.advance(config.accumulation)
    assert run.mixed.commits == 2 and run.mixed.growth_due and run.mixed.scale == 8
    run.advance(1)
    assert run.mixed.scale == 16 and run.mixed.batches == 1 and not run.mixed.growth_due

    # 3. Overflow consumes the batch, discards the whole window and halves to the floor.
    overflow = MixedPrecisionConfig(initial_scale=2 ** 24, minimum_scale=1,
                                    maximum_scale=2 ** 24, growth_interval=3)
    oconfig = TrainingConfig(mixed_precision=overflow)
    orun = TrainingRun(data, oconfig)
    orun.advance(2)
    kept = (orun.state.weights, orun.state.velocity)
    assert orun.mixed.batches == 0 and orun.mixed.skips == 2 and orun.mixed.scale == 2 ** 22
    orun.advance(1)
    assert (orun.state.weights, orun.state.velocity) == kept and orun.mixed.successes == 0

    # 4. Restart at a partial window and right after a discard gives the identical trajectory.
    continuous = TrainingRun(data, oconfig)
    continuous.advance(9)
    with TemporaryDirectory() as directory:
        store = CheckpointStore(directory)
        interrupted = TrainingRun(data, oconfig)
        interrupted.advance(4)
        store.save(interrupted)
        resumed = TrainingRun.resume(data, oconfig, store.load().snapshot)
        resumed.advance(5)
        assert encode(resumed.snapshot()) == encode(continuous.snapshot())
        assert resumed.order == continuous.order

    # 5. Old single precision mode and its checkpoint format stay available and unchanged.
    plain = TrainingRun(data, TrainingConfig())
    plain.advance(6)
    assert plain.mixed is None and 'mixed' not in plain.snapshot()
    return {'commits': run.mixed.commits, 'scale_after_growth': run.mixed.scale,
            'overflow_skips': orun.mixed.skips, 'scale_after_halving': orun.mixed.scale,
            'restart_bitwise_equal': True, 'fp32_mode_unchanged': True}


def _regression_gradient(weights, batch):
    dimension = len(weights)
    totals = [0.0] * dimension
    for row in batch:
        prediction = sum(w * x for w, x in zip(weights[:-1], row.features, strict=True)) + weights[-1]
        residual = prediction - row.target
        for i, feature in enumerate(row.features):
            totals[i] += residual * feature
        totals[-1] += residual
    return totals


WORKFLOWS = {'update': update, 'resume': resume, 'recover': recover, 'retain': retain, 'trace': trace}
WORKFLOWS.update(chain=checkpoint_chain, fork=independent_branch, compact=compact_checkpoint,
                 competing=competing_writers, checksum=corrupt_delta, mixed=mixed_precision)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description='Check recovery and journal durability with isolated checkpoint stores')
    parser.add_argument('workflow', nargs='?', default='all', choices=['all', *WORKFLOWS])
    selected = parser.parse_args().workflow
    names = tuple(WORKFLOWS) if selected == 'all' else (selected,)
    outcomes = {name: WORKFLOWS[name]() for name in names}
    print(json.dumps(dict(python=platform.python_version(), system=platform.system(),
                          machine=platform.machine(), workflows=outcomes), indent=2))
