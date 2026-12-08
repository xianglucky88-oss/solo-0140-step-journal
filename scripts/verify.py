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


def handoff_dataset():
    from stepjournal.data import Dataset, Sample

    rows = []
    for i in range(13):
        x = (i % 7) - 3.0
        y = ((i * 3) % 5) - 2.0
        target = 1.7 * x - 0.6 * y + 0.3 + 0.01 * i
        rows.append(Sample((x, y), target))
    return Dataset(tuple(rows))


def _max_abs(a, b):
    return max(abs(float(x) - float(y)) for x, y in zip(a, b, strict=True))


def handoff_check():
    """Window handoff with restart, reassignment, stale auth and OOO reports.

    Every chaos window is compared against the deterministic serial schedule:
    committed sample identities, contribution counts, update order and the
    pre-normalization gradient / momentum / parameters must agree within 1e-10
    (in practice bitwise identical because aggregation follows slot order).
    """
    import random
    from concurrent.futures import ThreadPoolExecutor
    from threading import Barrier
    from stepjournal import (CheckpointStore, LineageStore, TrainingConfig,
                             TrainingRun, WindowHandoff, AuthorizationRevoked,
                             SampleIdentityMismatch, WindowIncomplete)
    from stepjournal.handoff import task_gradient
    from stepjournal.json_codec import decode, encode
    from stepjournal.window_plan import accumulate_contributions, build_window_plan

    data = handoff_dataset()
    config = TrainingConfig(seed=101, batch_size=4, accumulation=3,
                            learning_rate=0.03, momentum=0.85)
    windows = 6
    a = config.accumulation

    # Serial ground truth: one plan + one serial window per iteration.
    reference = TrainingRun(data, config)
    expected_plans, expected_docs = [], []
    for _ in range(windows):
        expected_plans.append(build_window_plan(reference))
        reference.advance(a)
        expected_docs.append(decode(encode(reference.snapshot())))

    per_window = []
    max_gradient_diff = max_weight_diff = max_velocity_diff = 0.0
    stale_rejected = identity_rejected = duplicates_observed = 0

    with TemporaryDirectory() as directory:
        ledger = Path(directory) / 'handoff-ledger.sqlite3'
        driver = TrainingRun(data, config)

        for w in range(windows):
            rng = random.Random(9000 + w)
            h = WindowHandoff.create(driver, ledger, window_id=f'w{w}')
            plan = h.plan

            # Initial dispatch: every microbatch granted to a (simulated) node.
            first_grant = {slot: h.assign(slot, node_id=f'node-{slot % 3}')
                           for slot in range(a)}
            report_order = list(range(a))
            rng.shuffle(report_order)
            early_count = rng.randint(1, a - 1)
            early_slots = report_order[:early_count]
            remaining = report_order[early_count:]

            # Early reports arrive out of canonical order and are confirmed
            # durably before the simulated restart.
            for slot in early_slots:
                grant = first_grant[slot]
                grad = task_gradient(plan.base_weights, plan.tasks[slot], data)
                h.report(grant.token, grad, indices=plan.tasks[slot].indices,
                         report_id=f'w{w}-r{slot}')
            early_duplicate_slot = early_slots[0]
            early_grant = first_grant[early_duplicate_slot]
            early_grad = task_gradient(plan.base_weights,
                                       plan.tasks[early_duplicate_slot], data)
            duplicate = h.report(early_grant.token, early_grad,
                                 indices=plan.tasks[early_duplicate_slot].indices,
                                 report_id=f'w{w}-r{early_duplicate_slot}')
            assert duplicate.duplicate is True
            duplicates_observed += 1

            # Node exit / coordinator restart: a fresh handle reattaches to
            # the same durable ledger; confirmed contributions survive.
            h.close()
            h = WindowHandoff.open(ledger, data, config, window_id=f'w{w}')
            assert set(h.accepted_slots()) == set(early_slots)

            bad_slot = remaining[0]
            for position, slot in enumerate(remaining):
                old_grant = first_grant[slot]
                old_grad = task_gradient(plan.base_weights, plan.tasks[slot], data)

                # Handoff: unconfirmed task is reassigned; old auth dies.
                new_grant = h.assign(slot, node_id=f'replacement-w{w}')
                assert new_grant.generation == old_grant.generation + 1

                # Late report from the exited node carrying the invalidated token.
                try:
                    h.report(old_grant.token, old_grad,
                             indices=plan.tasks[slot].indices)
                except AuthorizationRevoked:
                    stale_rejected += 1
                else:
                    raise AssertionError('stale authorization report was accepted')

                if slot == bad_slot:
                    # A new node reports wrong sample identities once -> rejected.
                    correct_indices = plan.tasks[slot].indices
                    wrong_indices = tuple(correct_indices[1:] + correct_indices[:1])
                    if wrong_indices == correct_indices:
                        wrong_indices = tuple((i + 1) % len(data.samples)
                                              for i in correct_indices)
                    try:
                        h.report(new_grant.token, old_grad, indices=wrong_indices)
                    except SampleIdentityMismatch:
                        identity_rejected += 1
                    else:
                        raise AssertionError('sample identity mismatch was accepted')

                # Valid out-of-order report with the current authorization.
                grad = task_gradient(plan.base_weights, plan.tasks[slot], data)
                h.report(new_grant, grad, indices=plan.tasks[slot].indices)

            # Retry of an already confirmed early contribution (same auth/id).
            retry = h.report(early_grant.token, early_grad,
                             indices=plan.tasks[early_duplicate_slot].indices,
                             report_id=f'w{w}-r{early_duplicate_slot}')
            assert retry.duplicate is True
            duplicates_observed += 1

            assert h.missing_slots() == ()
            progress = h.progress()
            assert progress['accepted'] == a and progress['expected_examples'] == plan.expected_examples

            outcome = h.commit()
            assert outcome.replayed is False
            assert outcome.sample_sequence == expected_plans[w].sample_sequence
            assert outcome.slot_examples == tuple(t.examples for t in plan.tasks)
            assert outcome.sample_counts == dict(
                sorted({i: outcome.sample_sequence.count(i)
                        for i in set(outcome.sample_sequence)}.items()))

            # Pre-normalization gradient must match canonical serial aggregation.
            ref_gradient = accumulate_contributions(
                expected_plans[w],
                {slot: task_gradient(expected_plans[w].base_weights,
                                     expected_plans[w].tasks[slot], data)
                 for slot in range(a)}).gradient
            gd = _max_abs(outcome.gradient, ref_gradient)
            wd = _max_abs(outcome.run.state.weights, expected_docs[w]['state']['weights'])
            vd = _max_abs(outcome.run.state.velocity, expected_docs[w]['state']['velocity'])
            max_gradient_diff = max(max_gradient_diff, gd)
            max_weight_diff = max(max_weight_diff, wd)
            max_velocity_diff = max(max_velocity_diff, vd)
            assert gd <= 1e-10 and wd <= 1e-10 and vd <= 1e-10

            # Committed snapshot is exactly the serial snapshot bytes.
            expected_bytes = encode(expected_docs[w])
            assert encode(outcome.run.snapshot()) == expected_bytes

            # Commit is idempotent: a second commit replays, never updates twice.
            replay = h.commit()
            assert replay.replayed is True and replay.updates == outcome.updates
            assert encode(replay.run.snapshot()) == expected_bytes

            per_window.append({'window': w, 'tasks': [list(t.indices) for t in plan.tasks],
                               'examples': plan.expected_examples,
                               'cross_epoch_short_batch': any(
                                   t.examples < config.batch_size for t in plan.tasks)})
            driver = outcome.run

        # Incomplete window cannot commit (own ledger so seq does not collide).
        probe = WindowHandoff.create(TrainingRun(data, config),
                                     Path(directory) / 'probe-ledger.sqlite3',
                                     window_id='incomplete')
        probe_grant = probe.assign(0)
        probe_grad = task_gradient(probe.plan.base_weights, probe.plan.tasks[0], data)
        probe.report(probe_grant, probe_grad, indices=probe_grant.task.indices)
        try:
            probe.commit()
        except WindowIncomplete as error:
            assert error.missing == tuple(range(1, a))
        else:
            raise AssertionError('incomplete window committed')

        # Existing single-machine checkpoint/recovery stays interoperable.
        ckpt_store = CheckpointStore(Path(directory) / 'checkpoints')
        checkpoint_path = ckpt_store.save(driver)
        recovered = ckpt_store.load(lambda payload: TrainingRun.resume(data, config, payload))
        restored = TrainingRun.resume(data, config, recovered.snapshot)
        restored.advance(5)
        continuation = TrainingRun(data, config)
        continuation.advance(windows * a + 5)
        assert encode(restored.snapshot()) == encode(continuation.snapshot())

        # Lineage store can record the handoff-produced run unchanged.
        lineage = LineageStore(Path(directory) / 'lineage.sqlite3')
        revision = lineage.record('main', driver, expected=None)
        lineage_run = lineage.resume('main', data, config, revision=revision)
        assert encode(lineage_run.snapshot()) == encode(driver.snapshot())

        # Threaded, fully out-of-order reports through independent handles.
        thread_path = Path(directory) / 'thread-ledger.sqlite3'
        thread_base = TrainingRun(data, config)
        thread_base.advance(windows * a)
        threaded = WindowHandoff.create(thread_base, thread_path, window_id='thread-w')
        thread_base.advance(a)
        barrier = Barrier(a, timeout=10)

        def worker(slot):
            handle = WindowHandoff.open(thread_path, data, config, window_id='thread-w')
            grant = handle.assign(slot, node_id=f'thread-{slot}')
            gradient = task_gradient(threaded.plan.base_weights,
                                     threaded.plan.tasks[slot], data)
            barrier.wait()
            result = handle.report(grant, gradient, indices=grant.task.indices)
            handle.close()
            return result.slot

        with ThreadPoolExecutor(max_workers=a) as workers:
            slots_done = sorted(workers.map(worker, range(a)))
        assert slots_done == list(range(a))
        main_handle = WindowHandoff.open(thread_path, data, config, window_id='thread-w')
        threaded_outcome = main_handle.commit()
        assert encode(threaded_outcome.run.snapshot()) == encode(thread_base.snapshot())

    return {'windows': per_window, 'windows_committed': windows,
            'stale_authorizations_rejected': stale_rejected,
            'identity_mismatches_rejected': identity_rejected,
            'duplicate_reports_deduped': duplicates_observed,
            'max_abs_gradient_diff': max_gradient_diff,
            'max_abs_weight_diff': max_weight_diff,
            'max_abs_velocity_diff': max_velocity_diff,
            'exact_snapshot_match': True,
            'checkpoint_interop': str(checkpoint_path.name),
            'lineage_interop': revision,
            'threaded_out_of_order': True}


WORKFLOWS = {'update': update, 'resume': resume, 'recover': recover, 'retain': retain, 'trace': trace}
WORKFLOWS.update(chain=checkpoint_chain, fork=independent_branch, compact=compact_checkpoint,
                 competing=competing_writers, checksum=corrupt_delta, handoff=handoff_check)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description='Check recovery and journal durability with isolated checkpoint stores')
    parser.add_argument('workflow', nargs='?', default='all', choices=['all', *WORKFLOWS])
    selected = parser.parse_args().workflow
    names = tuple(WORKFLOWS) if selected == 'all' else (selected,)
    outcomes = {name: WORKFLOWS[name]() for name in names}
    print(json.dumps(dict(python=platform.python_version(), system=platform.system(),
                          machine=platform.machine(), workflows=outcomes), indent=2))
