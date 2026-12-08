import argparse
import json
import platform
from unittest import TestCase

from dataclasses import asdict, replace
from pathlib import Path
from tempfile import TemporaryDirectory
from stepjournal import CheckpointStore, Dataset, TrainingConfig, TrainingRun, UnavailableCheckpoint, WeightedTrainingRun
from stepjournal.fixtures import load_profile_data, regression_data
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


def audit_weighted_commits(data, order, config, commits):
    from stepjournal.predictor import predict
    from stepjournal.work_order import TOTAL_WEIGHT

    run = WeightedTrainingRun(data, order, config)
    size, dimension = len(data.samples), data.width + 1
    previous = order.initial
    weights, velocity = run.state.weights, run.state.velocity
    for commit in commits:
        window = []
        for _ in range(config.accumulation):
            before = run.order
            run.advance(1)
            after = run.order
            drawn = after.indices[:after.offset] if before.offset == size else before.indices[before.offset:after.offset]
            window.extend(drawn)
        counts = tuple(sum(1 for i in window if order.assignment[i] == c) for c in range(len(order.conditions)))
        assert counts == commit.counts and sum(counts) == len(window)
        for condition in range(len(order.conditions)):
            residuals = [predict(weights, data.samples[i].features) - data.samples[i].target
                         for i in window if order.assignment[i] == condition]
            if counts[condition]:
                risk = sum(r * r for r in residuals) / counts[condition]
                assert commit.risks[condition] is not None and abs(commit.risks[condition] - risk) <= 1e-9
            else:
                assert commit.risks[condition] is None and commit.allocation[condition] == previous[condition]
        assert all(type(weight) is int for weight in commit.allocation)
        assert sum(commit.allocation) == TOTAL_WEIGHT
        assert all(lower <= weight <= upper
                   for weight, lower, upper in zip(commit.allocation, order.lower, order.upper))
        transferred = sum(max(0, p - w) for p, w in zip(previous, commit.allocation))
        assert commit.transferred == transferred <= order.budget
        present = [c for c in range(len(counts)) if counts[c]]
        total = sum(commit.allocation[c] for c in present)
        gradient = []
        for axis in range(dimension):
            contribution = 0.0
            for condition in present:
                rows = [data.samples[i] for i in window if order.assignment[i] == condition]
                summed = sum((predict(weights, row.features) - row.target)
                             * (row.features[axis] if axis < dimension - 1 else 1.0) for row in rows)
                contribution += commit.allocation[condition] * summed / counts[condition]
            gradient.append(contribution / total)
        assert all(abs(a - b) <= 1e-9 for a, b in zip(gradient, commit.gradient))
        velocity = tuple(config.momentum * v + g for v, g in zip(velocity, gradient))
        weights = tuple(w - config.learning_rate * v for w, v in zip(weights, velocity))
        assert all(abs(a - b) <= 1e-9 for a, b in zip(weights, commit.weights))
        assert all(abs(a - b) <= 1e-9 for a, b in zip(velocity, commit.velocity))
        assert commit.update * config.accumulation == commit.batches
        previous = commit.allocation
    assert run.commits == commits and run.state.weights == commits[-1].weights
    return run


def weighted():
    data, order = load_profile_data()
    config = TrainingConfig(batch_size=2, accumulation=2)
    continuous = WeightedTrainingRun(data, order, config)
    start = continuous.advance(0)
    final = continuous.advance(30)
    commits = continuous.commits
    assert final.updates == len(commits) == 15 and final.mse < start.mse
    assert any(0 in commit.counts for commit in commits)
    audit_weighted_commits(data, order, config, commits)
    run = WeightedTrainingRun(data, order, config)
    run.advance(5)
    assert run.state.pending.batches == 1
    with TemporaryDirectory() as directory:
        store = CheckpointStore(directory)
        store.save(run)
        recovered = store.load()
        restored = WeightedTrainingRun.resume(data, order, config, recovered.snapshot)
        assert restored.state == run.state and restored.commits == run.commits
        restored.advance(25)
        assert encode(restored.snapshot()) == encode(continuous.snapshot())
        assignment = list(order.assignment)
        assignment[0], assignment[-1] = assignment[-1], assignment[0]
        changed_orders = (replace(order, budget=order.budget + 1),
                          replace(order, assignment=tuple(assignment)),
                          replace(order, priority=tuple(reversed(order.priority))),
                          replace(order, initial=(6000, 3000, 1000)))
        for changed in changed_orders:
            with TestCase().assertRaises(ValueError):
                WeightedTrainingRun.resume(data, changed, config, recovered.snapshot)
        with TestCase().assertRaises(ValueError):
            WeightedTrainingRun.resume(Dataset(tuple(reversed(data.samples))), order, config, recovered.snapshot)
        with TestCase().assertRaises(ValueError):
            WeightedTrainingRun.resume(data, order, TrainingConfig(seed=23), recovered.snapshot)
    return {'updates': final.updates, 'commits_audited': len(commits),
            'absent_condition_windows': sum(1 for commit in commits if 0 in commit.counts),
            'first_window_counts': dict(zip(order.conditions, commits[0].counts)),
            'final_allocation': dict(zip(order.conditions, commits[-1].allocation)),
            'initial_mse': start.mse, 'final_mse': final.mse,
            'mid_window_resume_bitwise_equal': True, 'work_order_change_rejected': True}


def allocation():
    from stepjournal.allocation import allocate
    from stepjournal.work_order import TOTAL_WEIGHT, WorkOrder

    def make_order(**overrides):
        base = dict(conditions=('a', 'b', 'c'), assignment=(), initial=(5000, 3000, 2000),
                    lower=(100, 100, 100), upper=(9900, 9900, 9900), priority=(0, 1, 2), budget=40)
        base.update(overrides)
        return WorkOrder(**base)

    def reference(previous, risks, order):
        best = mark = None
        boxes = []
        for condition in range(3):
            if risks[condition] is None:
                boxes.append((previous[condition],))
            else:
                boxes.append(range(max(order.lower[condition], previous[condition] - order.budget),
                                   min(order.upper[condition], previous[condition] + order.budget) + 1))
        for first in boxes[0]:
            for second in boxes[1]:
                third = TOTAL_WEIGHT - first - second
                combo = (first, second, third)
                if third not in boxes[2]:
                    continue
                moved = sum(max(0, p - w) for p, w in zip(previous, combo))
                if moved > order.budget:
                    continue
                objective = sum(combo[c] * risks[c] for c in range(3) if risks[c] is not None)
                key = (objective, -moved, tuple(combo[c] for c in order.priority))
                if mark is None or key > mark:
                    mark, best = key, combo
        return best

    cases = (
        ((5000, 3000, 2000), (1.0, 4.0, 2.0), make_order(), (4960, 3040, 2000)),
        ((5000, 3000, 2000), (1.0, 9.0, 2.0), make_order(upper=(9900, 3020, 9900)), (4960, 3020, 2020)),
        ((5000, 3000, 2000), (2.0, 2.0, 2.0), make_order(), (5000, 3000, 2000)),
        ((2000, 2000, 6000), (3.0, 3.0, 1.0), make_order(priority=(1, 0, 2)), (2000, 2040, 5960)),
        ((4000, 4000, 2000), (1.0, 1.0, 5.0), make_order(), (4000, 3960, 2040)),
        ((2000, 5000, 3000), (None, 4.0, 1.0), make_order(), (2000, 5040, 2960)),
        ((5000, 130, 4870), (5.0, 1.0, 3.0), make_order(), (5040, 100, 4860)),
        ((6000, 2000, 2000), (1.0, 2.0, 3.0), make_order(), (5960, 2000, 2040)),
    )
    for previous, risks, order, expected in cases:
        assert allocate(previous, risks, order) == expected == reference(previous, risks, order)
    for invalid in (dict(initial=(5000, 3000, 1000)),
                    dict(lower=(0, 100, 100)),
                    dict(lower=(4000, 4000, 4000)),
                    dict(upper=(90, 9900, 9900)),
                    dict(priority=(0, 0, 1)),
                    dict(budget=-1)):
        with TestCase().assertRaises(ValueError):
            make_order(**invalid)
    return {'allocations_checked': len(cases), 'total_weight': TOTAL_WEIGHT, 'invalid_orders_rejected': 6}


WORKFLOWS = {'update': update, 'resume': resume, 'recover': recover, 'retain': retain, 'trace': trace}
WORKFLOWS.update(chain=checkpoint_chain, fork=independent_branch, compact=compact_checkpoint,
                 competing=competing_writers, checksum=corrupt_delta)
WORKFLOWS.update(weighted=weighted, allocation=allocation)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description='Check recovery and journal durability with isolated checkpoint stores')
    parser.add_argument('workflow', nargs='?', default='all', choices=['all', *WORKFLOWS])
    selected = parser.parse_args().workflow
    names = tuple(WORKFLOWS) if selected == 'all' else (selected,)
    outcomes = {name: WORKFLOWS[name]() for name in names}
    print(json.dumps(dict(python=platform.python_version(), system=platform.system(),
                          machine=platform.machine(), workflows=outcomes), indent=2))
