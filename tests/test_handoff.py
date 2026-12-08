"""Behavioral contract tests for in-window handoff.

Runs with the standard library only::

    python3 -B -m unittest tests.test_handoff -v

The suite also executes the real multi-process handoff scenario through
subprocesses sharing one SQLite ledger, so restart and cross-node durability
are exercised rather than simulated in-process.
"""

import os
import subprocess
import sys
import tempfile
import unittest
from concurrent.futures import ThreadPoolExecutor
from threading import Barrier, Thread
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from stepjournal import (  # noqa: E402
    CheckpointStore,
    Dataset,
    Sample,
    TrainingConfig,
    TrainingRun,
    WindowHandoff,
    AuthorizationInvalid,
    AuthorizationRevoked,
    DuplicateContribution,
    HandoffIdentityError,
    SampleIdentityMismatch,
    TaskConfirmed,
    WindowIncomplete,
    WindowWorker,
)
from stepjournal.handoff import task_gradient  # noqa: E402
from stepjournal.fixtures import regression_data  # noqa: E402
from stepjournal.json_codec import decode, encode  # noqa: E402
from stepjournal.window_plan import (  # noqa: E402
    accumulate_contributions,
    build_window_plan,
)


def cross_dataset():
    """13 samples / 2 features: batches of 4 with a one-sample epoch tail."""
    rows = []
    for i in range(13):
        x = (i % 7) - 3.0
        y = ((i * 3) % 5) - 2.0
        target = 1.7 * x - 0.6 * y + 0.3 + 0.01 * i
        rows.append(Sample((x, y), target))
    return Dataset(tuple(rows))


def cross_config():
    return TrainingConfig(seed=101, batch_size=4, accumulation=3,
                          learning_rate=0.03, momentum=0.85)


def max_abs(a, b):
    return max(abs(float(x) - float(y)) for x, y in zip(a, b, strict=True))


def serial_windows(data, config, count):
    run = TrainingRun(data, config)
    plans, docs = [], []
    for _ in range(count):
        plans.append(build_window_plan(run))
        run.advance(config.accumulation)
        docs.append(decode(encode(run.snapshot())))
    return run, plans, docs


class HandoffEquivalenceTests(unittest.TestCase):
    def setUp(self):
        self._tmp = tempfile.TemporaryDirectory()
        self.dir = Path(self._tmp.name)
        self.data = cross_dataset()
        self.config = cross_config()

    def tearDown(self):
        self._tmp.cleanup()

    def test_out_of_order_reports_match_serial_exactly(self):
        _, plans, docs = serial_windows(self.data, self.config, 1)
        plan = plans[0]
        ledger = self.dir / 'ledger.sqlite3'
        handoff = WindowHandoff.create(TrainingRun(self.data, self.config), ledger,
                                       window_id='w0')

        grants = {slot: handoff.assign(slot, node_id=f'node-{slot}')
                  for slot in range(self.config.accumulation)}
        # Deliberately reverse canonical order.
        for slot in reversed(range(self.config.accumulation)):
            grant = grants[slot]
            gradient = grant.compute_gradient(self.data)
            handoff.report(grant, gradient, indices=grant.task.indices)

        outcome = handoff.commit()
        self.assertEqual(outcome.sample_sequence, plan.sample_sequence)
        self.assertEqual(outcome.slot_examples, tuple(t.examples for t in plan.tasks))
        self.assertEqual(encode(outcome.run.snapshot()), encode(docs[0]))

        ref_gradient = accumulate_contributions(
            plan, {s: task_gradient(plan.base_weights, plan.tasks[s], self.data)
                   for s in range(plan.accumulation)}).gradient
        self.assertEqual(max_abs(outcome.gradient, ref_gradient), 0.0)
        self.assertEqual(max_abs(outcome.run.state.weights, docs[0]['state']['weights']), 0.0)
        self.assertEqual(max_abs(outcome.run.state.velocity, docs[0]['state']['velocity']), 0.0)

    def test_chaos_handoff_restart_and_duplicates_match_serial(self):
        windows = 4
        _, plans, docs = serial_windows(self.data, self.config, windows)
        ledger = self.dir / 'chaos.sqlite3'
        driver = TrainingRun(self.data, self.config)

        for w in range(windows):
            handoff = WindowHandoff.create(driver, ledger, window_id=f'w{w}')
            plan = handoff.plan
            grants = {s: handoff.assign(s, node_id=f'node-{s}')
                      for s in range(plan.accumulation)}

            # Confirm slot 0 before the restart; report slot 1 too in OOO order.
            early = [0]
            handoff.report(grants[0], grants[0].compute_gradient(self.data),
                           report_id=f'w{w}-e0')
            handoff.report(grants[1], grants[1].compute_gradient(self.data),
                           indices=plan.tasks[1].indices, report_id=f'w{w}-e1')
            duplicate = handoff.report(grants[0].token,
                                       task_gradient(plan.base_weights, plan.tasks[0], self.data),
                                       indices=plan.tasks[0].indices,
                                       report_id=f'w{w}-e0')
            self.assertTrue(duplicate.duplicate)

            # Simulate node exit + coordinator restart.
            handoff.close()
            handoff = WindowHandoff.open(ledger, self.data, self.config, window_id=f'w{w}')
            self.assertEqual(set(handoff.accepted_slots()), {0, 1})

            # Reassign the remaining slot: old authorization must die.
            old = grants[2]
            new = handoff.assign(2, node_id='replacement')
            self.assertEqual(new.generation, old.generation + 1)
            with self.assertRaises(AuthorizationRevoked):
                handoff.report(old.token, old.compute_gradient(self.data),
                               indices=plan.tasks[2].indices)

            # Wrong sample identities are rejected; correct report then accepted.
            bad = tuple(plan.tasks[2].indices[1:] + plan.tasks[2].indices[:1])
            if bad == plan.tasks[2].indices:
                bad = tuple((i + 1) % len(self.data.samples) for i in plan.tasks[2].indices)
            with self.assertRaises(SampleIdentityMismatch):
                handoff.report(new.token, new.compute_gradient(self.data), indices=bad)
            handoff.report(new, new.compute_gradient(self.data),
                           indices=plan.tasks[2].indices)

            self.assertEqual(handoff.missing_slots(), ())
            outcome = handoff.commit()
            self.assertFalse(outcome.replayed)
            self.assertEqual(outcome.sample_sequence, plans[w].sample_sequence)
            self.assertEqual(outcome.sample_counts,
                             dict(sorted({i: outcome.sample_sequence.count(i)
                                          for i in set(outcome.sample_sequence)}.items())))
            self.assertEqual(encode(outcome.run.snapshot()), encode(docs[w]))

            replay = handoff.commit()
            self.assertTrue(replay.replayed)
            self.assertEqual(replay.updates, outcome.updates)
            driver = outcome.run

    def test_adopt_dead_serial_node_mid_window(self):
        serial = TrainingRun(self.data, self.config)
        serial.advance(3 * self.config.accumulation + 1)  # one prefix microbatch
        truth = TrainingRun(self.data, self.config)
        truth.advance(4 * self.config.accumulation)

        # Via a live mid-window run.
        ledger = self.dir / 'adopt-live.sqlite3'
        handoff = WindowHandoff.adopt(serial, ledger, window_id='adopt-live')
        self.assertEqual(handoff.accepted_slots(), (0,))
        for slot in range(1, self.config.accumulation):
            grant = handoff.assign(slot, node_id='takeover')
            handoff.report(grant, grant.compute_gradient(self.data))
        outcome = handoff.commit()
        self.assertEqual(encode(outcome.run.snapshot()), encode(truth.snapshot()))

        # Via the original checkpoint + serial recovery entry.
        store = CheckpointStore(self.dir / 'ckpt')
        store.save(serial)
        recovered = store.load(lambda payload: TrainingRun.resume(self.data, self.config, payload))
        dead = TrainingRun.resume(self.data, self.config, recovered.snapshot)
        ledger2 = self.dir / 'adopt-ckpt.sqlite3'
        handoff2 = WindowHandoff.adopt(dead, ledger2, window_id='adopt-ckpt')
        self.assertEqual(handoff2.accepted_slots(), (0,))
        for slot in range(1, self.config.accumulation):
            grant = handoff2.assign(slot, node_id='takeover')
            handoff2.report(grant, grant.compute_gradient(self.data))
        outcome2 = handoff2.commit()
        self.assertEqual(encode(outcome2.run.snapshot()), encode(truth.snapshot()))


class AuthorizationAndDedupTests(unittest.TestCase):
    def setUp(self):
        self._tmp = tempfile.TemporaryDirectory()
        self.dir = Path(self._tmp.name)
        self.data = regression_data()
        self.config = TrainingConfig()
        self.handoff = WindowHandoff.create(TrainingRun(self.data, self.config),
                                            self.dir / 'ledger.sqlite3', window_id='w')

    def tearDown(self):
        self._tmp.cleanup()

    def test_unknown_token_rejected(self):
        with self.assertRaises(AuthorizationInvalid):
            self.handoff.report('not-a-token', (0.0, 0.0, 0.0))

    def test_revoke_explicit_token(self):
        grant = self.handoff.assign(0)
        self.assertEqual(self.handoff.revoke(grant), 1)
        with self.assertRaises(AuthorizationRevoked):
            self.handoff.report(grant.token, grant.compute_gradient(self.data))

    def test_reassign_invalidates_old_authorization(self):
        old = self.handoff.assign(0, node_id='a')
        new = self.handoff.assign(0, node_id='b')
        with self.assertRaises(AuthorizationRevoked):
            self.handoff.report(old.token, old.compute_gradient(self.data))
        result = self.handoff.report(new, new.compute_gradient(self.data))
        self.assertFalse(result.duplicate)

    def test_duplicate_payload_and_report_id_count_once(self):
        grant = self.handoff.assign(0)
        gradient = grant.compute_gradient(self.data)
        first = self.handoff.report(grant, gradient, report_id='id-1')
        second = self.handoff.report(grant.token, gradient, report_id='id-1')
        self.assertFalse(first.duplicate)
        self.assertTrue(second.duplicate)
        self.assertEqual(len(self.handoff.contributions()), 1)

        # A confirmed slot cannot be dispatched again.
        with self.assertRaises(TaskConfirmed):
            self.handoff.assign(0)
        # Other slots remain dispatchable.
        self.assertIsNotNone(self.handoff.assign(1))

    def test_different_payload_for_filled_slot_rejected(self):
        grant = self.handoff.assign(0)
        self.handoff.report(grant, grant.compute_gradient(self.data))
        # The slot's grant is still valid; a conflicting report is a duplicate violation.
        with self.assertRaises(DuplicateContribution):
            self.handoff.report(grant.token, (1.0, 2.0, 3.0))

    def test_identity_change_refused_on_reopen(self):
        self.handoff.close()
        with self.assertRaises(HandoffIdentityError):
            WindowHandoff.open(self.dir / 'ledger.sqlite3', self.data,
                               TrainingConfig(seed=999))

    def test_incomplete_window_commit_reports_missing(self):
        grant = self.handoff.assign(0)
        self.handoff.report(grant, grant.compute_gradient(self.data))
        with self.assertRaises(WindowIncomplete) as ctx:
            self.handoff.commit()
        self.assertEqual(ctx.exception.missing, (1, 2))


class DurabilityAndInteropTests(unittest.TestCase):
    def setUp(self):
        self._tmp = tempfile.TemporaryDirectory()
        self.dir = Path(self._tmp.name)
        self.data = regression_data()
        self.config = TrainingConfig(seed=7, batch_size=3, accumulation=2)

    def tearDown(self):
        self._tmp.cleanup()

    def _complete(self, handoff):
        for slot in range(handoff.plan.accumulation):
            grant = handoff.assign(slot, node_id=f'node-{slot}')
            handoff.report(grant, grant.compute_gradient(self.data))
        return handoff.commit()

    def test_confirmed_contributions_survive_restart(self):
        path = self.dir / 'durable.sqlite3'
        first = WindowHandoff.create(TrainingRun(self.data, self.config), path,
                                     window_id='w0')
        grant0 = first.assign(0)
        first.report(grant0, grant0.compute_gradient(self.data))
        first.close()

        reopened = WindowHandoff.open(path, self.data, self.config, window_id='w0')
        self.assertEqual(reopened.accepted_slots(), (0,))
        grant1 = reopened.assign(1)
        reopened.report(grant1, grant1.compute_gradient(self.data))
        outcome = reopened.commit()

        truth = TrainingRun(self.data, self.config)
        truth.advance(self.config.accumulation)
        self.assertEqual(encode(outcome.run.snapshot()), encode(truth.snapshot()))

        # Reopen the committed window and replay without applying a second update.
        again = WindowHandoff.open_latest(path, self.data, self.config)
        replay = again.commit()
        self.assertTrue(replay.replayed)
        self.assertEqual(replay.updates, 1)

    def test_directory_ledger_path_convention(self):
        ledger_dir = self.dir / 'ledger-dir'
        ledger_dir.mkdir()
        handoff = WindowHandoff.create(TrainingRun(self.data, self.config), ledger_dir)
        self.assertTrue((ledger_dir / 'handoff-ledger.sqlite3').exists())
        reopened = WindowHandoff.open(ledger_dir, self.data, self.config)
        self.assertEqual(reopened.window_id, handoff.window_id)

    def test_checkpoint_and_lineage_interop(self):
        path = self.dir / 'interop.sqlite3'
        handoff = WindowHandoff.create(TrainingRun(self.data, self.config), path)
        outcome = self._complete(handoff)
        run = outcome.run

        store = CheckpointStore(self.dir / 'checkpoints')
        destination = store.save(run)
        recovered = store.load(lambda payload: TrainingRun.resume(self.data, self.config, payload))
        restored = TrainingRun.resume(self.data, self.config, recovered.snapshot)
        restored.advance(4)
        continuation = TrainingRun(self.data, self.config)
        continuation.advance(self.config.accumulation + 4)
        self.assertEqual(encode(restored.snapshot()), encode(continuation.snapshot()))
        self.assertTrue(destination.exists())

        from stepjournal import LineageStore
        lineage = LineageStore(self.dir / 'lineage.sqlite3')
        revision = lineage.record('main', run, expected=None)
        lineage_run = lineage.resume('main', self.data, self.config, revision=revision)
        self.assertEqual(encode(lineage_run.snapshot()), encode(run.snapshot()))

    def test_run_handoff_convenience_and_worker_helper(self):
        run = TrainingRun(self.data, self.config)
        run.advance(self.config.accumulation)  # park at boundary
        path = self.dir / 'worker.sqlite3'
        handoff = run.handoff(path, window_id='via-run')
        worker = WindowWorker(handoff, 'worker-1')
        self.assertIsNotNone(worker.run_one())
        self.assertEqual(handoff.accepted_slots(), (0,))
        while handoff.missing_slots():
            assignment = worker.claim()
            self.assertIsNotNone(assignment)
            worker.submit(assignment, worker.compute(assignment))
        outcome = handoff.commit()
        truth = TrainingRun(self.data, self.config)
        truth.advance(2 * self.config.accumulation)
        self.assertEqual(encode(outcome.run.snapshot()), encode(truth.snapshot()))


class ConcurrencyTests(unittest.TestCase):
    def setUp(self):
        self._tmp = tempfile.TemporaryDirectory()
        self.dir = Path(self._tmp.name)
        self.data = cross_dataset()
        self.config = cross_config()

    def tearDown(self):
        self._tmp.cleanup()

    def test_threaded_out_of_order_through_separate_handles(self):
        path = self.dir / 'threads.sqlite3'
        base = TrainingRun(self.data, self.config)
        base.advance(2 * self.config.accumulation)
        WindowHandoff.create(base, path, window_id='thread-w')
        base.advance(self.config.accumulation)  # expected post-window state
        barrier = Barrier(self.config.accumulation, timeout=10)

        def worker(slot):
            handle = WindowHandoff.open(path, self.data, self.config, window_id='thread-w')
            grant = handle.assign(slot, node_id=f'thread-{slot}')
            gradient = task_gradient(handle.plan.base_weights, handle.plan.tasks[slot], self.data)
            barrier.wait()
            result = handle.report(grant, gradient, indices=grant.task.indices)
            handle.close()
            return result.slot

        with ThreadPoolExecutor(max_workers=self.config.accumulation) as pool:
            done = sorted(pool.map(worker, range(self.config.accumulation)))
        self.assertEqual(done, list(range(self.config.accumulation)))

        coordinator = WindowHandoff.open(path, self.data, self.config, window_id='thread-w')
        outcome = coordinator.commit()
        self.assertEqual(encode(outcome.run.snapshot()), encode(base.snapshot()))

    def test_concurrent_contenders_per_slot_single_contribution_wins(self):
        path = self.dir / 'contend.sqlite3'
        data, config = self.data, self.config
        slots = config.accumulation
        contenders = 6
        WindowHandoff.create(TrainingRun(data, config), path, window_id='c')
        barrier = Barrier(slots * contenders, timeout=15)
        unexpected = []

        def contender(slot, index):
            handle = None
            try:
                handle = WindowHandoff.open(path, data, config, window_id='c')
                barrier.wait()
                try:
                    grant = handle.assign(slot, node_id=f'c-{slot}-{index}')
                except TaskConfirmed:
                    # The slot was filled by a rival before this dispatch.
                    return
                gradient = grant.compute_gradient(data)
                try:
                    handle.report(grant, gradient, indices=grant.task.indices)
                except (AuthorizationRevoked, DuplicateContribution):
                    # Superseded authorization or a rival won the slot.
                    pass
            except Exception as exc:  # pragma: no cover - reported as failure
                unexpected.append(repr(exc))
            finally:
                if handle is not None:
                    handle.close()

        threads = [Thread(target=contender, args=(slot, index))
                   for slot in range(slots) for index in range(contenders)]
        for thread in threads:
            thread.start()
        for thread in threads:
            thread.join(timeout=30)
        self.assertFalse(any(thread.is_alive() for thread in threads))
        self.assertEqual(unexpected, [])

        coordinator = WindowHandoff.open(path, data, config, window_id='c')
        contributions = coordinator.contributions()
        self.assertEqual(sorted(item.slot for item in contributions), list(range(slots)))
        # The winner of every slot reported the canonical planned identities.
        plan = coordinator.plan
        for item in contributions:
            self.assertEqual(item.indices, plan.tasks[item.slot].indices)
        outcome = coordinator.commit()
        truth = TrainingRun(data, config)
        truth.advance(slots)
        self.assertEqual(encode(outcome.run.snapshot()), encode(truth.snapshot()))

    def test_multiprocess_reports_share_durable_ledger(self):
        data = regression_data()
        config = TrainingConfig()  # accumulation=3 -> three slot processes
        path = self.dir / 'multi.sqlite3'
        coordinator = WindowHandoff.create(TrainingRun(data, config), path, window_id='mp')
        coordinator.close()

        child_code = (
            'import sys\n'
            'from stepjournal import WindowHandoff, TrainingConfig\n'
            'from stepjournal.fixtures import regression_data\n'
            'path, slot = sys.argv[1], int(sys.argv[2])\n'
            'data, config = regression_data(), TrainingConfig()\n'
            'h = WindowHandoff.open(path, data, config, window_id="mp")\n'
            'grant = h.assign(slot, node_id=f"proc-{slot}")\n'
            'gradient = grant.compute_gradient(data)\n'
            'result = h.report(grant, gradient)\n'
            'assert not result.duplicate\n'
            'h.close()\n'
        )
        env = dict(os.environ, PYTHONPATH=str(ROOT))
        processes = []
        for slot in range(config.accumulation):
            proc = subprocess.run(
                [sys.executable, '-B', '-c', child_code, str(path), str(slot)],
                cwd=str(ROOT), env=env, capture_output=True, text=True, timeout=60)
            self.assertEqual(proc.returncode, 0,
                             msg=f'child slot {slot} failed:\n{proc.stderr}')
            processes.append(proc)

        coordinator = WindowHandoff.open(path, data, config, window_id='mp')
        self.assertEqual(set(coordinator.accepted_slots()), set(range(config.accumulation)))
        outcome = coordinator.commit()
        truth = TrainingRun(data, config)
        truth.advance(config.accumulation)
        self.assertEqual(encode(outcome.run.snapshot()), encode(truth.snapshot()))


class OriginalSerialPathTests(unittest.TestCase):
    def test_serial_training_and_recovery_still_work(self):
        data, config = regression_data(), TrainingConfig()
        run = TrainingRun(data, config)
        before = run.advance(0)
        old_weights = run.state.weights
        partial = run.advance(2)
        self.assertEqual(run.state.weights, old_weights)
        self.assertEqual(partial.pending_examples, 6)
        after = run.advance(28)
        self.assertEqual(after.updates, 10)
        self.assertEqual(after.pending_examples, 0)
        self.assertLess(after.mse, before.mse / 4)

        with tempfile.TemporaryDirectory() as directory:
            store = CheckpointStore(directory)
            store.save(run)
            recovered = store.load()
            restored = TrainingRun.resume(data, config, recovered.snapshot)
            restored.advance(0)
            self.assertEqual(encode(restored.snapshot()), encode(run.snapshot()))
            restored.advance(25)
            continuous = TrainingRun(data, config)
            continuous.advance(55)
            self.assertEqual(encode(restored.snapshot()), encode(continuous.snapshot()))


if __name__ == '__main__':
    unittest.main(verbosity=2)
