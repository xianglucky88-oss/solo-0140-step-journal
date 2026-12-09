import re
import sqlite3
from contextlib import closing, contextmanager
from pathlib import Path

from .engine import TrainingRun
from .json_codec import decode, encode
from .lineage_read import lineage_history, restore_snapshot
from .snapshots_delta import digest_snapshot, snapshot_delta


class HeadChanged(ValueError):
    """The writer's expected branch head is stale."""


class LineageStore:
    """A transactional checkpoint log with immutable branch ancestry."""

    def __init__(self, path, max_delta_depth=8):
        if type(max_delta_depth) is not int or max_delta_depth < 0:
            raise ValueError('maximum delta depth must be a nonnegative integer')
        self.max_delta_depth = max_delta_depth
        self.path = Path(path)
        self.path.parent.mkdir(parents=True, exist_ok=True)
        with closing(self._connect()) as db:
            db.execute('PRAGMA journal_mode=WAL')
            db.executescript('''
                CREATE TABLE IF NOT EXISTS training_revision (
                    revision INTEGER PRIMARY KEY,
                    parent INTEGER REFERENCES training_revision(revision),
                    batch INTEGER NOT NULL,
                    kind TEXT NOT NULL CHECK (kind IN ('full', 'delta')),
                    digest TEXT NOT NULL,
                    payload BLOB NOT NULL);
                CREATE TABLE IF NOT EXISTS training_branch (
                    name TEXT PRIMARY KEY,
                    revision INTEGER NOT NULL REFERENCES training_revision(revision));
            ''')

    def _connect(self):
        db = sqlite3.connect(self.path, timeout=10)
        db.execute('PRAGMA foreign_keys=ON')
        return db

    @contextmanager
    def _transaction(self, write=False):
        with closing(self._connect()) as db, db:
            db.execute('BEGIN IMMEDIATE' if write else 'BEGIN')
            yield db

    @staticmethod
    def _head(db, branch):
        if not isinstance(branch, str) or not re.fullmatch(r'[a-zA-Z0-9][a-zA-Z0-9_.-]{0,63}', branch):
            raise ValueError('invalid checkpoint branch name')
        row = db.execute('SELECT revision FROM training_branch WHERE name=?', (branch,)).fetchone()
        return row[0] if row else None

    def head(self, branch):
        with self._transaction() as db:
            return self._head(db, branch)

    def record(self, branch, run, *, expected):
        """Publish a snapshot only if expected still names the current head."""
        if expected is not None and (type(expected) is not int or expected < 1):
            raise ValueError('expected head must be a positive revision or None')
        full = encode(run.snapshot())
        current = decode(full)
        batch = current['state']['batches']
        digest = digest_snapshot(current)
        with self._transaction(write=True) as db:
            head = self._head(db, branch)
            if head != expected:
                raise HeadChanged(f'{branch} moved from {expected} to {head}')
            kind, data = 'full', full
            if head is not None:
                prior, depth = restore_snapshot(db, head)
                if (prior['data'], prior['config']) != (current['data'], current['config']):
                    raise ValueError('checkpoint branch requires the same dataset and configuration')
                if digest == digest_snapshot(prior):
                    return head
                if batch <= prior['state']['batches']:
                    raise ValueError('checkpoint batch must advance its branch')
                if depth < self.max_delta_depth:
                    delta = encode(snapshot_delta(prior, current))
                    if len(delta) < len(full):
                        kind, data = 'delta', delta
            cursor = db.execute('INSERT INTO training_revision(parent, batch, kind, digest, payload) VALUES (?, ?, ?, ?, ?)',
                                (head, batch, kind, digest, data))
            revision = cursor.lastrowid
            db.execute('INSERT INTO training_branch VALUES (?, ?) ON CONFLICT(name) DO UPDATE SET revision=excluded.revision',
                       (branch, revision))
            return revision

    def resume(self, branch, dataset, config, *, revision=None):
        with self._transaction() as db:
            head = self._head(db, branch)
            selected = self._reachable(db, head, revision)
            snapshot, _ = restore_snapshot(db, selected)
        return TrainingRun.resume(dataset, config, snapshot)

    @staticmethod
    def _reachable(db, head, requested):
        if head is None:
            raise ValueError('checkpoint branch is empty')
        if requested is None:
            return head
        if type(requested) is not int or not any(row[0] == requested for row in lineage_history(db, head)):
            raise ValueError('revision is not in checkpoint branch ancestry')
        return requested

    def fork(self, source, target, *, revision=None):
        with self._transaction(write=True) as db:
            if self._head(db, target) is not None:
                raise HeadChanged(f'checkpoint branch already exists: {target}')
            selected = self._reachable(db, self._head(db, source), revision)
            restore_snapshot(db, selected)
            db.execute('INSERT INTO training_branch VALUES (?, ?)', (target, selected))
            return selected

    def history(self, branch):
        with self._transaction() as db:
            return tuple(dict(revision=rev, parent=parent, batch=batch, kind=kind, digest=digest, bytes=len(payload))
                         for rev, parent, batch, kind, digest, payload in lineage_history(db, self._head(db, branch)))

    def materialize(self, branch, *, revision=None):
        """Replace a delta by an equivalent full checkpoint without moving any branch."""
        with self._transaction(write=True) as db:
            selected = self._reachable(db, self._head(db, branch), revision)
            snapshot, depth = restore_snapshot(db, selected)
            if depth:
                db.execute("UPDATE training_revision SET kind='full', payload=? WHERE revision=?",
                           (encode(snapshot), selected))
            return depth

    def slim(self, *, max_reads=None, read_limit=None, max_payload_reads=None,
             read_budget=None, max_artifacts=None, limit=None, max_read=None,
             reads_limit=None, max_read_count=None, required=None, required_revisions=None,
             must_resume=None, keep_revisions=None, resumable=None, protect=None,
             protected_versions=None, keep=None, keep_versions=None, destination=None,
             depth_limit=None, in_place=False):
        """One-shot library slimming with a per-recovery payload-read cap.

        Builds an optimal slimmed representation (a new database next to this
        one by default) where every explicitly required revision and every
        branch head stays resumable reading at most ``max_reads`` payload
        artifacts per recovery.  Returns a :class:`~stepjournal.slimming.SlimmingResult`.
        The source store is left untouched in copy mode.
        """
        from .slimming_store import slim_library
        return slim_library(
            self, destination=destination, max_reads=max_reads, read_limit=read_limit,
            max_payload_reads=max_payload_reads, read_budget=read_budget,
            max_artifacts=max_artifacts, limit=limit, max_read=max_read,
            reads_limit=reads_limit, max_read_count=max_read_count, required=required,
            required_revisions=required_revisions, must_resume=must_resume,
            keep_revisions=keep_revisions, resumable=resumable, protect=protect,
            protected_versions=protected_versions, keep=keep, keep_versions=keep_versions,
            depth_limit=depth_limit, in_place=in_place)

    def plan_slim(self, *, max_reads=None, read_limit=None, max_payload_reads=None,
                  read_budget=None, max_artifacts=None, limit=None, max_read=None,
                  reads_limit=None, max_read_count=None, required=None,
                  required_revisions=None, must_resume=None, keep_revisions=None,
                  resumable=None, protect=None, protected_versions=None, keep=None,
                  keep_versions=None, depth_limit=None):
        """Compute the optimal slimming plan without writing any database."""
        from .slimming_store import plan_library_slim
        return plan_library_slim(
            self, max_reads=max_reads, read_limit=read_limit,
            max_payload_reads=max_payload_reads, read_budget=read_budget,
            max_artifacts=max_artifacts, limit=limit, max_read=max_read,
            reads_limit=reads_limit, max_read_count=max_read_count, required=required,
            required_revisions=required_revisions, must_resume=must_resume,
            keep_revisions=keep_revisions, resumable=resumable, protect=protect,
            protected_versions=protected_versions, keep=keep, keep_versions=keep_versions,
            depth_limit=depth_limit)

    # Alternative vocabulary aliases.
    slim_down = slim
    slim_library = slim
    compact_library = slim
    prune_library = slim
