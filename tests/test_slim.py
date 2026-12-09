"""unittest coverage for the one-shot library slimming feature.

Runs under both ``python3 -m unittest discover -s tests`` and ``pytest``.
The heavier exhaustive oracle suite lives in ``scripts/test_slim.py``.
"""

import sys
import tempfile
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from stepjournal import (  # noqa: E402
    LineageStore,
    RevisionNotResumable,
    TrainingConfig,
    TrainingRun,
    slim_library,
)
from stepjournal.fixtures import regression_data  # noqa: E402
from stepjournal.slimming_plan import (  # noqa: E402
    HISTORY,
    MATERIALIZED,
    ORIGINAL,
    LibraryGraph,
    RevisionNode,
    plan_slimming,
)


def build_library(directory):
    data, config = regression_data(), TrainingConfig()
    store = LineageStore(Path(directory) / 'checkpoints.sqlite3', max_delta_depth=4)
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
    return store, data, config, (r1, r2, r3, r4)


class SlimmingEndToEndTests(unittest.TestCase):
    def test_one_shot_budget_required_and_heads(self):
        with tempfile.TemporaryDirectory() as directory:
            store, data, config, (r1, r2, r3, r4) = build_library(directory)
            result = store.slim(max_reads=2, required=[r2])
            plan = result.plan

            self.assertTrue(plan.optimal)
            self.assertEqual(set(plan.protected), {r2, r3, r4})
            self.assertTrue(all(plan.read_counts[r] <= 2 for r in plan.protected))

            main_report = result.store.resume_report('main', data, config)
            branch_report = result.store.resume_report('experiment', data, config)
            middle_report = result.store.resume_report('main', data, config, revision=r2)
            self.assertLessEqual(main_report.reads, 2)
            self.assertLessEqual(branch_report.reads, 2)
            self.assertLessEqual(middle_report.reads, 2)

            continuous = TrainingRun(data, config)
            continuous.advance(6)
            self.assertEqual(main_report.run.snapshot(), continuous.snapshot())
            self.assertEqual(branch_report.run.snapshot(), continuous.snapshot())
            self.assertEqual(
                middle_report.run.snapshot(),
                store.resume('main', data, config, revision=r2).snapshot())

            # Metadata for every version remains available.
            self.assertEqual(list(result.store.versions()), [r1, r2, r3, r4])
            for rev in (r1, r2, r3, r4):
                info = result.store.revision_info(rev)
                self.assertIsNotNone(info['digest'])
                self.assertIn(info['parent'], (None, r1, r2))

            # History-only versions are explicitly non-resumable.
            self.assertIn(r1, plan.history_only)
            with self.assertRaises(RevisionNotResumable):
                result.store.resume('main', data, config, revision=r1)

            # The original library and its artifacts remain readable.
            self.assertEqual(store.resume('main', data, config).snapshot(),
                             continuous.snapshot())
            self.assertEqual([row['revision'] for row in store.history('main')],
                             [r3, r2, r1])

            # Dedup accounting counts the identical sibling delta once.
            self.assertEqual(plan.payload_bytes, 7752)
            self.assertEqual(plan.per_revision_bytes - plan.payload_bytes, 521)
            accounting = result.store.library_bytes()
            self.assertEqual(accounting['payload_bytes'], plan.payload_bytes)

    def test_alias_keywords_and_plan_only(self):
        with tempfile.TemporaryDirectory() as directory:
            store, _data, _config, (r1, r2, r3, r4) = build_library(directory)
            plan = store.plan_slim(read_limit=2, required_revisions=[r2])
            self.assertEqual(plan.max_reads, 2)
            self.assertIn(r3, plan.protected)
            result = slim_library(store.path, limit=1, keep=[r2],
                                  destination=Path(directory) / 'alias.slim')
            self.assertEqual(result.read_limit, 1)
            self.assertTrue(all(result.plan.read_counts[r] == 1
                                for r in result.plan.protected))
            self.assertTrue(result.path.exists())

    def test_invalid_budget(self):
        with tempfile.TemporaryDirectory() as directory:
            store, _d, _c, _revs = build_library(directory)
            for bad in (0, -1, 2.0, '2', True):
                with self.assertRaises(ValueError):
                    store.slim(max_reads=bad)

    def test_corruption_blocks_publication(self):
        import sqlite3
        from contextlib import closing
        from stepjournal import InvalidLineage

        with tempfile.TemporaryDirectory() as directory:
            store, _d, _c, (r1, r2, r3, r4) = build_library(directory)
            with closing(sqlite3.connect(store.path)) as db, db:
                db.execute('UPDATE training_revision SET digest=? WHERE revision=?',
                           ('x' * 64, r2))
            destination = Path(directory) / 'never.slim'
            with self.assertRaises(InvalidLineage):
                store.slim(max_reads=2, destination=destination)
            self.assertFalse(destination.exists())


class OptimalityOracleTests(unittest.TestCase):
    def test_matches_exhaustive_oracle_on_small_graph(self):
        # Hand-built graph with controlled sizes and one shared payload.
        nodes = {}
        shared_payload = bytes([2]) * 10  # identical artifact bytes for rev 2 and 4
        specs = [
            (1, None, 'full', 100, 100),
            (2, 1, 'delta', 10, 900),
            (3, 2, 'delta', 12, 905),
            (4, 2, 'delta', 10, 900),  # same bytes as rev 2 (shared portion)
        ]
        for rev, parent, kind, size, full_size in specs:
            payload = shared_payload if rev in (2, 4) else bytes([rev]) * size
            full_payload = bytes([rev + 10]) * full_size
            nodes[rev] = RevisionNode(rev, parent, rev, kind, f'd{rev}',
                                      payload, full_payload)
        graph = LibraryGraph(nodes=nodes, branches=(('main', 3), ('exp', 4)),
                            depth_limit=8)
        plan = plan_slimming(graph, max_reads=2, required=[2])
        self.assertTrue(plan.optimal)

        # Independent brute force.
        from itertools import product
        revs = sorted(nodes)

        def options(rev):
            return ((HISTORY, ORIGINAL) if nodes[rev].kind == 'full'
                    else (HISTORY, ORIGINAL, MATERIALIZED))

        protected = plan.protected
        best = None
        for choice in product(*(options(r) for r in revs)):
            forms = dict(zip(revs, choice, strict=True))

            def recover(target):
                reads = deltas = 0
                cur = target
                while cur is not None:
                    node = nodes[cur]
                    form = forms[cur]
                    if form == HISTORY:
                        return None
                    reads += 1
                    if form == MATERIALIZED or node.kind == 'full':
                        return reads, deltas
                    deltas += 1
                    cur = node.parent
                return None

            if any((got := recover(t)) is None or got[0] > 2 for t in protected):
                continue
            legal_deltas = True
            for rev, node in nodes.items():
                if node.kind == 'delta' and forms[rev] == ORIGINAL:
                    got = recover(rev)
                    if got is None or got[1] > 8:
                        legal_deltas = False
                        break
            if not legal_deltas:
                continue
            contents = set()
            total = 0
            for rev, form in forms.items():
                if form == HISTORY:
                    continue
                node = nodes[rev]
                raw = node.payload if form == ORIGINAL else node.full_payload
                if raw not in contents:
                    contents.add(raw)
                    total += len(raw)
            best = total if best is None else min(best, total)
        self.assertEqual(plan.payload_bytes, best)


if __name__ == '__main__':
    unittest.main()
