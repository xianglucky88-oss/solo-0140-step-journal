import re
import sqlite3
from contextlib import closing, contextmanager
from pathlib import Path

from .engine import TrainingRun
from .json_codec import decode, encode
from .lineage_read import lineage_history, restore_snapshot
from .privacy import PrivacyConfig
from .release import BudgetRejected, ReleaseLedger, RequestReused
from .snapshots_delta import digest_snapshot, snapshot_delta


class HeadChanged(ValueError):
    """The writer's expected branch head is stale."""


def _is_private(snapshot):
    return 'privacy' in snapshot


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
            ReleaseLedger(db, ensure_schema=True)

    def _connect(self):
        # Autocommit mode disables the driver's implicit transactions so our
        # explicit BEGIN IMMEDIATE is the sole transaction boundary. Otherwise
        # the driver emits its own BEGIN and the manual one runs against the
        # wrong transaction, which under scheduling pressure can let two writers
        # read the same stale head.
        db = sqlite3.connect(self.path, timeout=30, isolation_level=None)
        db.execute('PRAGMA foreign_keys=ON')
        return db

    @contextmanager
    def _transaction(self, write=False):
        db = self._connect()
        try:
            db.execute('BEGIN IMMEDIATE' if write else 'BEGIN')
            yield db
            db.execute('COMMIT')
        except BaseException:
            if db.in_transaction:
                db.execute('ROLLBACK')
            raise
        finally:
            db.close()

    @staticmethod
    def _head(db, branch):
        if not isinstance(branch, str) or not re.fullmatch(r'[a-zA-Z0-9][a-zA-Z0-9_.-]{0,63}', branch):
            raise ValueError('invalid checkpoint branch name')
        row = db.execute('SELECT revision FROM training_branch WHERE name=?', (branch,)).fetchone()
        return row[0] if row else None

    def head(self, branch):
        with self._transaction() as db:
            return self._head(db, branch)

    def _insert_revision(self, db, *, head, current, batch, digest, full):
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
        return cursor.lastrowid

    @staticmethod
    def _move_branch(db, branch, revision):
        db.execute('INSERT INTO training_branch VALUES (?, ?) ON CONFLICT(name) DO UPDATE SET revision=excluded.revision',
                   (branch, revision))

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
            if ReleaseLedger(db).pool_of(branch) is not None and _is_private(current):
                raise BudgetRejected('private branches can only advance through a charged release')
            revision = self._insert_revision(db, head=head, current=current, batch=batch,
                                             digest=digest, full=full)
            self._move_branch(db, branch, revision)
            return revision

    def create_budget(self, pool, allowance):
        """Create the integer allowance shared by every branch bound to this pool."""

        with self._transaction(write=True) as db:
            return ReleaseLedger(db).create_pool(pool, allowance)

    def budget_balance(self, pool):
        with self._transaction() as db:
            return ReleaseLedger(db).balance(pool)

    def refill_budget(self, pool, amount):
        with self._transaction(write=True) as db:
            return ReleaseLedger(db).refill(pool, amount)

    def budget_pool(self, branch):
        with self._transaction() as db:
            return ReleaseLedger(db).pool_of(branch)

    def release_receipt(self, request_id):
        with self._transaction() as db:
            return ReleaseLedger(db).receipt(request_id)

    def release(self, branch, run, *, expected, pool, request_id):
        """Publish one complete private window and charge the shared pool atomically.

        Only a run whose pending window is empty can be released. The checkpoint
        insert, branch pointer move and budget decrement share one transaction,
        so a restart never shows a moved head without the charge or a charge
        without the head. Re-sending request_id returns the original receipt.
        """

        if expected is not None and (type(expected) is not int or expected < 1):
            raise ValueError('expected head must be a positive revision or None')
        if getattr(run, 'privacy', None) is None:
            raise BudgetRejected('only private training runs can consume a release budget')
        if run.state.pending.batches:
            raise BudgetRejected('only complete windows can be released')

        full = encode(run.snapshot())
        current = decode(full)
        if not _is_private(current):
            raise BudgetRejected('only private training runs can consume a release budget')
        batch, window, digest = current['state']['batches'], current['state']['updates'], digest_snapshot(current)
        if window < 1:
            raise BudgetRejected('at least one complete window is required')

        with self._transaction(write=True) as db:
            ledger = ReleaseLedger(db)
            prior = ledger.receipt(request_id)
            if prior is not None:
                head = self._head(db, branch)
                if (prior.branch, prior.pool, prior.window, prior.revision, prior.digest) != (
                        branch, pool, window, head, digest):
                    raise RequestReused(f'request {request_id} was already spent on another release')
                return prior

            head = self._head(db, branch)
            if head != expected:
                raise HeadChanged(f'{branch} moved from {expected} to {head}')
            if head is not None:
                prior, _ = restore_snapshot(db, head)
                if window <= prior['state']['updates']:
                    raise BudgetRejected('release window must advance beyond the published head')
            revision = self._insert_revision(db, head=head, current=current, batch=batch,
                                             digest=digest, full=full)
            receipt = ledger.charge(request_id=request_id, branch=branch, pool=pool, window=window,
                                    revision=revision, digest=digest)
            self._move_branch(db, branch, revision)
            return receipt

    def resume(self, branch, dataset, config, *, revision=None):
        with self._transaction() as db:
            head = self._head(db, branch)
            selected = self._reachable(db, head, revision)
            snapshot, _ = restore_snapshot(db, selected)
        if _is_private(snapshot):
            from .private_engine import PrivateTrainingRun

            return PrivateTrainingRun.resume(dataset, config, PrivacyConfig(**snapshot['privacy']), snapshot)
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
