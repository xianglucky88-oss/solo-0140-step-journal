"""In-window handoff for out-of-order contributions from multiple nodes.

The serial recovery entry (``TrainingRun.resume`` / ``CheckpointStore.load``)
reconstructs a single ordered run.  It cannot absorb reports for one
*uncommitted* accumulation window arriving from replacement nodes out of order.
This module adds the missing coordination layer while keeping the serial
schedule, microbatch boundaries and the single update boundary intact:

* :class:`WindowPlan` fixes the canonical microbatch order and sample
  identities for the window (see :mod:`stepjournal.window_plan`).
* :class:`HandoffStore` is a durable SQLite ledger of window plans, task
  grants (authorizations) and accepted contributions.  Accepted contributions
  survive process/restart; every acceptance is atomic and each slot accepts at
  most one contribution.
* :class:`WindowHandoff` is the coordinator handle used by nodes:
  ``assign`` issues a fresh authorization for an unconfirmed microbatch
  (reassignment invalidates earlier tokens), ``report`` accepts a contribution
  in any order after checking the authorization, and ``commit`` aggregates the
  slots in canonical order and performs exactly one optimizer update.

The committed :class:`~stepjournal.engine.TrainingRun` is structurally and
bit-for-bit equal to a continuously serial run at the same batch count, and can
be saved/loaded through the existing checkpoint and lineage stores.
"""

import secrets
import sqlite3
import threading
import time
from contextlib import contextmanager
from dataclasses import dataclass, field, replace
from math import isfinite
from pathlib import Path

from .gradient import gradient
from .identities import config_identity, data_identity
from .json_codec import decode, encode
from .window_plan import (
    TaskPlan,
    WindowPlan,
    accumulate_contributions,
    build_adopted_plan,
    build_committed_run,
    build_window_plan,
    finalize_window_state,
    plan_from_document,
    plan_to_document,
)

LEDGER_FILENAME = 'handoff-ledger.sqlite3'


class HandoffError(ValueError):
    """Base class for handoff protocol violations."""


class HandoffIdentityError(HandoffError):
    """The ledger window is bound to different data or configuration."""


class AuthorizationInvalid(HandoffError):
    """The report carries an unknown or malformed authorization token."""


class AuthorizationRevoked(AuthorizationInvalid):
    """The authorization was superseded by reassignment or explicitly revoked."""


class TaskConfirmed(HandoffError):
    """A microbatch already has an accepted contribution."""


class DuplicateContribution(HandoffError):
    """A second, differing contribution arrives for an already filled slot."""


class SampleIdentityMismatch(HandoffError):
    """A report's sample identities or gradient do not match the planned task."""


class WindowIncomplete(HandoffError):
    """Commit was requested before every microbatch contributed."""

    def __init__(self, window_id, missing):
        super().__init__(f'window {window_id} is missing slots {tuple(missing)}')
        self.window_id = window_id
        self.missing = tuple(missing)


class WindowCommitted(HandoffError):
    """The window has already been committed and no longer accepts changes."""


@dataclass(frozen=True)
class Assignment:
    """A granted task dispatch: everything a worker needs to compute a report."""

    window_id: str
    slot: int
    generation: int
    token: str
    node_id: str | None
    task: object
    base_weights: tuple[float, ...]
    dimension: int

    def compute_gradient(self, dataset):
        """Compute the raw microbatch gradient against the window-base weights."""
        return task_gradient(self.base_weights, self.task, dataset)


@dataclass(frozen=True)
class Contribution:
    """An accepted (or replayed duplicate) slot contribution."""

    window_id: str
    slot: int
    gradient: tuple[float, ...]
    indices: tuple[int, ...]
    examples: int
    node_id: str | None
    report_id: str | None
    duplicate: bool = False


@dataclass(frozen=True)
class CommitOutcome:
    """Result of committing a complete window."""

    window_id: str
    seq: int
    run: object
    gradient: tuple[float, ...]
    sample_sequence: tuple[int, ...]
    slot_examples: tuple[int, ...]
    sample_counts: dict
    replayed: bool
    checkpoint_path: object = field(default=None, compare=False)

    @property
    def updates(self):
        return self.run.state.updates

    @property
    def state(self):
        return self.run.state

    def snapshot(self):
        return self.run.snapshot()


def task_gradient(weights, task, dataset):
    """Raw gradient for one planned microbatch using the library arithmetic."""
    rows = [dataset.samples[index] for index in task.indices]
    return gradient(tuple(weights), rows)


def _now():
    return time.time()


def _new_token():
    return secrets.token_hex(24)


class HandoffStore:
    """Durable transactional ledger for handoff windows.

    One connection per store handle with a process-local lock; SQLite file
    locking additionally serializes handles in other processes.  Every public
    mutation is a single transaction, so concurrent reports can never create
    two accepted contributions for one slot.
    """

    def __init__(self, path):
        raw = str(path)
        if raw != ':memory:':
            location = Path(raw)
            if location.exists() and location.is_dir():
                location = location / LEDGER_FILENAME
            elif location.suffix.lower() not in ('.sqlite3', '.sqlite', '.db'):
                # A suffix-less path names a ledger directory.
                location = location / LEDGER_FILENAME
            location.parent.mkdir(parents=True, exist_ok=True)
            raw = str(location)
        self.path = raw
        self._lock = threading.RLock()
        self._db = sqlite3.connect(raw, timeout=10, check_same_thread=False,
                                    isolation_level=None)
        self._db.row_factory = sqlite3.Row
        self._db.execute('PRAGMA busy_timeout=10000')
        self._db.execute('PRAGMA synchronous=FULL')
        if raw != ':memory:':
            self._db.execute('PRAGMA journal_mode=WAL')
        self._create_schema()

    def close(self):
        with self._lock:
            self._db.close()

    @contextmanager
    def _transaction(self, write=False):
        with self._lock:
            try:
                self._db.execute('BEGIN IMMEDIATE' if write else 'BEGIN')
                yield self._db
                self._db.execute('COMMIT')
            except Exception:
                try:
                    self._db.execute('ROLLBACK')
                except sqlite3.Error:
                    pass
                raise

    def _create_schema(self):
        self._db.executescript('''
            CREATE TABLE IF NOT EXISTS handoff_window (
                window_id TEXT PRIMARY KEY,
                seq INTEGER NOT NULL UNIQUE,
                data_id TEXT NOT NULL,
                config_id TEXT NOT NULL,
                dimension INTEGER NOT NULL,
                status TEXT NOT NULL CHECK (status IN ('open', 'committed')),
                plan BLOB NOT NULL,
                committed_snapshot BLOB,
                created_at REAL NOT NULL,
                committed_at REAL
            );
            CREATE TABLE IF NOT EXISTS handoff_grant (
                window_id TEXT NOT NULL REFERENCES handoff_window(window_id),
                slot INTEGER NOT NULL,
                generation INTEGER NOT NULL,
                token TEXT NOT NULL UNIQUE,
                node_id TEXT,
                revoked INTEGER NOT NULL DEFAULT 0,
                issued_at REAL NOT NULL,
                PRIMARY KEY (window_id, slot, generation)
            );
            CREATE TABLE IF NOT EXISTS handoff_contribution (
                window_id TEXT NOT NULL,
                slot INTEGER NOT NULL,
                grant_token TEXT NOT NULL,
                node_id TEXT,
                report_id TEXT,
                gradient BLOB NOT NULL,
                indices BLOB NOT NULL,
                examples INTEGER NOT NULL,
                received_at REAL NOT NULL,
                PRIMARY KEY (window_id, slot),
                UNIQUE (window_id, report_id)
            );
        ''')

    # ------------------------------------------------------------------ windows

    def create_window(self, plan, plan_document):
        payload = encode(plan_document)
        with self._transaction(write=True) as db:
            try:
                db.execute(
                    'INSERT INTO handoff_window '
                    '(window_id, seq, data_id, config_id, dimension, status, plan, created_at) '
                    'VALUES (?, ?, ?, ?, ?, ?, ?, ?)',
                    (plan.window_id, plan.seq, plan.data_id, plan.config_id,
                     plan.dimension, 'open', payload, _now()))
            except sqlite3.IntegrityError as exc:
                raise HandoffError(f'handoff window already exists: {plan.window_id}') from exc

    def fetch_window(self, window_id):
        with self._transaction() as db:
            row = db.execute('SELECT * FROM handoff_window WHERE window_id=?',
                             (window_id,)).fetchone()
        return dict(row) if row else None

    def fetch_latest_window(self, *, open_only=False):
        clause = "WHERE status='open'" if open_only else ''
        with self._transaction() as db:
            row = db.execute(
                f'SELECT * FROM handoff_window {clause} ORDER BY seq DESC LIMIT 1'
            ).fetchone()
        return dict(row) if row else None

    def list_windows(self):
        with self._transaction() as db:
            rows = db.execute(
                'SELECT window_id, seq, status FROM handoff_window ORDER BY seq'
            ).fetchall()
        return tuple(dict(row) for row in rows)

    def mark_committed(self, window_id, snapshot_payload):
        with self._transaction(write=True) as db:
            db.execute(
                "UPDATE handoff_window SET status='committed', committed_snapshot=?, "
                'committed_at=? WHERE window_id=?',
                (snapshot_payload, _now(), window_id))

    # ------------------------------------------------------------------- grants

    def assign_grant(self, window_id, slot, node_id):
        token = _new_token()
        with self._transaction(write=True) as db:
            window = db.execute('SELECT status FROM handoff_window WHERE window_id=?',
                                (window_id,)).fetchone()
            if window is None:
                raise HandoffError(f'unknown handoff window: {window_id}')
            if window['status'] != 'open':
                raise WindowCommitted(f'window {window_id} is already committed')
            filled = db.execute(
                'SELECT 1 FROM handoff_contribution WHERE window_id=? AND slot=?',
                (window_id, slot)).fetchone()
            if filled is not None:
                raise TaskConfirmed(f'slot {slot} of window {window_id} already has a contribution')
            row = db.execute(
                'SELECT COALESCE(MAX(generation), 0) AS generation FROM handoff_grant '
                'WHERE window_id=? AND slot=?', (window_id, slot)).fetchone()
            generation = row['generation'] + 1
            # Handing the task to a new authorization invalidates every older one.
            db.execute(
                'UPDATE handoff_grant SET revoked=1 WHERE window_id=? AND slot=? '
                'AND generation < ?', (window_id, slot, generation))
            db.execute(
                'INSERT INTO handoff_grant '
                '(window_id, slot, generation, token, node_id, revoked, issued_at) '
                'VALUES (?, ?, ?, ?, ?, 0, ?)',
                (window_id, slot, generation, token, node_id, _now()))
            grant = self._grant_dict(db.execute(
                'SELECT * FROM handoff_grant WHERE token=?', (token,)).fetchone())
        return grant

    def fetch_grant(self, token):
        with self._transaction() as db:
            row = db.execute('SELECT * FROM handoff_grant WHERE token=?', (token,)).fetchone()
        return self._grant_dict(row) if row else None

    def current_grant(self, window_id, slot):
        with self._transaction() as db:
            row = db.execute(
                'SELECT * FROM handoff_grant WHERE window_id=? AND slot=? '
                'ORDER BY generation DESC LIMIT 1', (window_id, slot)).fetchone()
        return self._grant_dict(row) if row else None

    def revoke_grant(self, *, token=None, window_id=None, slot=None):
        with self._transaction(write=True) as db:
            if token is not None:
                cursor = db.execute('UPDATE handoff_grant SET revoked=1 WHERE token=?',
                                     (token,))
            else:
                if window_id is None or slot is None:
                    raise ValueError('revoke requires a token or (window_id, slot)')
                cursor = db.execute(
                    'UPDATE handoff_grant SET revoked=1 WHERE window_id=? AND slot=?',
                    (window_id, slot))
            return cursor.rowcount

    # -------------------------------------------------------------- reports

    def record_report(self, *, token, gradient, indices, examples, node_id, report_id):
        """Atomically validate authorization/dedup and store the contribution.

        Returns ``(outcome, contribution_dict)`` where outcome is
        ``'accepted'`` or ``'duplicate'``.  Protocol violations raise before
        any state is committed.
        """
        gradient_json = encode([float(value) for value in gradient])
        indices_json = encode([int(value) for value in indices])
        with self._transaction(write=True) as db:
            grant_row = db.execute('SELECT * FROM handoff_grant WHERE token=?',
                                   (token,)).fetchone()
            if grant_row is None:
                raise AuthorizationInvalid('unknown handoff authorization token')
            window_id, slot = grant_row['window_id'], grant_row['slot']
            window = db.execute('SELECT * FROM handoff_window WHERE window_id=?',
                                (window_id,)).fetchone()
            if window is None:
                raise AuthorizationInvalid('authorization references a missing window')
            if window['status'] != 'open':
                raise WindowCommitted(f'window {window_id} is already committed')
            current = db.execute(
                'SELECT * FROM handoff_grant WHERE window_id=? AND slot=? '
                'ORDER BY generation DESC LIMIT 1', (window_id, slot)).fetchone()
            if current['token'] != token or current['revoked'] or grant_row['revoked']:
                raise AuthorizationRevoked(
                    f'authorization for window {window_id} slot {slot} is no longer valid')

            existing = db.execute(
                'SELECT * FROM handoff_contribution WHERE window_id=? AND slot=?',
                (window_id, slot)).fetchone()
            if existing is not None:
                same_payload = (decode(existing['gradient']) == [float(v) for v in gradient]
                               and decode(existing['indices']) == [int(v) for v in indices])
                same_report = report_id is not None and existing['report_id'] == report_id
                if same_payload or same_report:
                    return 'duplicate', self._contribution_dict(existing)
                raise DuplicateContribution(
                    f'slot {slot} of window {window_id} already accepted a different contribution')

            if report_id is not None:
                clash = db.execute(
                    'SELECT 1 FROM handoff_contribution WHERE window_id=? AND report_id=?',
                    (window_id, report_id)).fetchone()
                if clash is not None:
                    raise DuplicateContribution(
                        f'report id {report_id!r} was already used for window {window_id}')

            try:
                db.execute(
                    'INSERT INTO handoff_contribution '
                    '(window_id, slot, grant_token, node_id, report_id, gradient, indices, '
                    'examples, received_at) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)',
                    (window_id, slot, token, node_id, report_id,
                     bytes(gradient_json), bytes(indices_json), int(examples), _now()))
            except sqlite3.IntegrityError as exc:
                raise DuplicateContribution(
                    f'slot {slot} of window {window_id} already has a contribution') from exc
            row = db.execute(
                'SELECT * FROM handoff_contribution WHERE window_id=? AND slot=?',
                (window_id, slot)).fetchone()
            return 'accepted', self._contribution_dict(row)

    def list_contributions(self, window_id):
        with self._transaction() as db:
            rows = db.execute(
                'SELECT * FROM handoff_contribution WHERE window_id=? ORDER BY slot',
                (window_id,)).fetchall()
        return tuple(self._contribution_dict(row) for row in rows)

    def seed_contribution(self, window_id, slot, gradient, indices, examples,
                          *, source='serial-prefix'):
        """Durably register a contribution already produced by a serial node.

        Used by :meth:`WindowHandoff.adopt` for the microbatches the exited
        node processed in canonical order before the handoff.  The gradient is
        recomputed from the canonical plan, so it is identical to the serial
        partial accumulator's per-slot term.
        """
        with self._transaction(write=True) as db:
            existing = db.execute(
                'SELECT 1 FROM handoff_contribution WHERE window_id=? AND slot=?',
                (window_id, slot)).fetchone()
            if existing is not None:
                raise TaskConfirmed(f'slot {slot} of window {window_id} already has a contribution')
            db.execute(
                'INSERT INTO handoff_contribution '
                '(window_id, slot, grant_token, node_id, report_id, gradient, indices, '
                'examples, received_at) VALUES (?, ?, ?, ?, NULL, ?, ?, ?, ?)',
                (window_id, slot, source, source,
                 bytes(encode([float(value) for value in gradient])),
                 bytes(encode([int(value) for value in indices])),
                 int(examples), _now()))
            row = db.execute(
                'SELECT * FROM handoff_contribution WHERE window_id=? AND slot=?',
                (window_id, slot)).fetchone()
        return self._contribution_dict(row)

    def get_committed_snapshot(self, window_id):
        window = self.fetch_window(window_id)
        if window is None or window['committed_snapshot'] is None:
            return None
        return decode(window['committed_snapshot'])

    @staticmethod
    def _grant_dict(row):
        return {'window_id': row['window_id'], 'slot': row['slot'],
                'generation': row['generation'], 'token': row['token'],
                'node_id': row['node_id'], 'revoked': bool(row['revoked'])}

    @staticmethod
    def _contribution_dict(row):
        return {'window_id': row['window_id'], 'slot': row['slot'],
                'gradient': tuple(decode(row['gradient'])),
                'indices': tuple(decode(row['indices'])),
                'examples': row['examples'], 'node_id': row['node_id'],
                'report_id': row['report_id']}


class WindowHandoff:
    """Coordinator handle for one accumulation window.

    Use :meth:`create` to open a window from a :class:`TrainingRun` parked at
    an update boundary, and :meth:`open` / :meth:`open_latest` to reattach to a
    durable ledger after a restart or from another node/process.
    """

    def __init__(self, ledger, dataset=None, config=None, window_id=None, plan=None):
        """Construct a coordinator.

        Supported forms:

        * internal (used by the classmethods):
          ``WindowHandoff(store, dataset, config, window_id, plan)``;
        * convenience reattach: ``WindowHandoff(path, dataset, config,
          window_id=None)`` loads ``window_id`` (newest open window when
          omitted) from the ledger at ``path``.  To create a window use
          :meth:`create` (or :meth:`adopt`).
        """
        self._closed = False
        if isinstance(ledger, HandoffStore):
            if plan is None:
                # Convenience form with an existing store instance.
                self.store = ledger
                self.dataset, self.config = dataset, config
                window_id = self._resolve_window_id(window_id)
                self._load_plan(window_id)
                return
            self.store = ledger
            self.dataset = dataset
            self.config = config
            self.window_id = window_id
            self.plan = plan
            return

        self.store = HandoffStore(ledger)
        self.dataset = dataset
        self.config = config
        if dataset is None or config is None:
            raise TypeError('WindowHandoff requires dataset and config')
        window_id = self._resolve_window_id(window_id)
        self._load_plan(window_id)

    def _resolve_window_id(self, window_id):
        if window_id is not None:
            return window_id
        row = self.store.fetch_latest_window(open_only=True)
        if row is None:
            raise HandoffError('no open handoff window; use WindowHandoff.create(run, ledger)')
        return row['window_id']

    def _load_plan(self, window_id):
        row = self.store.fetch_window(window_id)
        if row is None:
            raise HandoffError(f'unknown handoff window: {window_id}')
        if row['data_id'] != data_identity(self.dataset) or \
                row['config_id'] != config_identity(self.config):
            raise HandoffIdentityError(
                'handoff window dataset or configuration identity differs')
        plan = plan_from_document(decode(row['plan']))
        if plan.window_id != window_id:
            raise HandoffError('handoff window plan identity disagreement')
        self.window_id = window_id
        self.plan = plan

    # ------------------------------------------------------------------ opening

    @classmethod
    def create(cls, run, ledger, *, window_id=None):
        """Create and persist a new window plan from a boundary-parked run."""
        store = ledger if isinstance(ledger, HandoffStore) else HandoffStore(ledger)
        plan = build_window_plan(run, window_id=window_id)
        store.create_window(plan, plan_to_document(plan))
        return cls(store, run.dataset, run.config, plan.window_id, plan)

    @classmethod
    def adopt(cls, run, ledger, *, window_id=None):
        """Take over a window a serial node died inside.

        The run may hold a partial pending accumulator (``k`` of
        ``accumulation`` microbatches already processed in canonical order).
        The full canonical plan is reconstructed from the configured seed and
        the live cursor is verified against that replay; the ``k`` prefix
        contributions are registered as confirmed (recomputed from the plan so
        the aggregate stays bitwise serial).  Remaining slots are dispatched
        and reported through the normal out-of-order protocol.
        """
        store = ledger if isinstance(ledger, HandoffStore) else HandoffStore(ledger)
        plan, prefix = build_adopted_plan(run, window_id=window_id)
        store.create_window(plan, plan_to_document(plan))
        handle = cls(store, run.dataset, run.config, plan.window_id, plan)
        for slot in range(prefix):
            task = plan.tasks[slot]
            gradient = task_gradient(plan.base_weights, task, run.dataset)
            store.seed_contribution(plan.window_id, slot, gradient, task.indices,
                                    task.examples, source='serial-prefix')
        return handle

    @classmethod
    def open(cls, ledger, dataset, config, *, window_id=None):
        """Reopen a specific open window (or the newest open one)."""
        store = ledger if isinstance(ledger, HandoffStore) else HandoffStore(ledger)
        if window_id is None:
            row = store.fetch_latest_window(open_only=True)
            if row is None:
                raise HandoffError('no open handoff window found in ledger')
            window_id = row['window_id']
        return cls._attach(store, dataset, config, window_id)

    @classmethod
    def open_latest(cls, ledger, dataset, config):
        """Attach to the newest window regardless of its commit status."""
        store = ledger if isinstance(ledger, HandoffStore) else HandoffStore(ledger)
        row = store.fetch_latest_window(open_only=False)
        if row is None:
            raise HandoffError('handoff ledger contains no windows')
        return cls._attach(store, dataset, config, row['window_id'])

    @classmethod
    def _attach(cls, store, dataset, config, window_id):
        return cls(store, dataset, config, window_id)

    def close(self):
        self._closed = True
        self.store.close()

    def _ensure_active(self):
        if self._closed:
            raise HandoffError('handoff handle is closed')

    # ------------------------------------------------------------- observation

    @property
    def status(self):
        row = self.store.fetch_window(self.window_id)
        return row['status'] if row else 'missing'

    @property
    def window_plan(self):
        return self.plan

    def accepted_slots(self):
        return tuple(item['slot'] for item in self.store.list_contributions(self.window_id))

    def missing_slots(self):
        accepted = set(self.accepted_slots())
        return tuple(slot for slot in range(self.plan.accumulation) if slot not in accepted)

    def contributions(self):
        return tuple(Contribution(
            window_id=item['window_id'], slot=item['slot'], gradient=item['gradient'],
            indices=item['indices'], examples=item['examples'], node_id=item['node_id'],
            report_id=item['report_id'])
            for item in self.store.list_contributions(self.window_id))

    def progress(self):
        contributions = self.store.list_contributions(self.window_id)
        return {'window_id': self.window_id, 'slots': self.plan.accumulation,
                'accepted': len(contributions), 'missing': self.missing_slots(),
                'accepted_examples': sum(item['examples'] for item in contributions),
                'expected_examples': self.plan.expected_examples,
                'status': self.status}

    # ------------------------------------------------------------ task dispatch

    def assign(self, slot, node_id=None):
        """Grant (or re-grant) microbatch ``slot`` to ``node_id``.

        Reassigning an unconfirmed slot issues a new authorization generation
        and invalidates every previous token for that slot.
        """
        self._ensure_active()
        if type(slot) is not int or not 0 <= slot < self.plan.accumulation:
            raise ValueError(f'slot must be an integer in [0, {self.plan.accumulation})')
        grant = self.store.assign_grant(self.window_id, slot, node_id)
        return Assignment(
            window_id=self.window_id, slot=slot, generation=grant['generation'],
            token=grant['token'], node_id=grant['node_id'], task=self.plan.task(slot),
            base_weights=self.plan.base_weights, dimension=self.plan.dimension)

    def claim(self, node_id=None):
        """Assign the lowest-numbered slot without a accepted contribution."""
        for slot in self.missing_slots():
            return self.assign(slot, node_id=node_id)
        return None

    dispatch = assign

    def revoke(self, authorization):
        """Invalidate a token (an :class:`Assignment` or raw token string)."""
        self._ensure_active()
        token = self._token_of(authorization)
        return self.store.revoke_grant(token=token)

    def revoke_slot(self, slot):
        """Invalidate the current authorization for ``slot``."""
        self._ensure_active()
        return self.store.revoke_grant(window_id=self.window_id, slot=slot)

    # ----------------------------------------------------------------- reports

    def report(self, authorization, gradient, *, indices=None, examples=None,
               report_id=None, node_id=None):
        """Submit a microbatch contribution out of order.

        ``authorization`` is the token string (or :class:`Assignment`) from
        :meth:`assign`.  ``gradient`` is the raw pre-normalization gradient
        computed against the window-base weights; ``indices`` must equal the
        planned ordered sample identities of the slot.
        """
        self._ensure_active()
        token = self._token_of(authorization)
        if report_id is not None and (not isinstance(report_id, str) or not report_id):
            raise ValueError('report_id must be a nonempty string')

        grant = self.store.fetch_grant(token)
        if grant is None:
            raise AuthorizationInvalid('unknown handoff authorization token')
        slot = grant['slot']
        task = self.plan.task(slot)

        gradient_tuple = self._validate_gradient(gradient)
        if indices is None:
            indices_tuple = task.indices
        else:
            indices_tuple = tuple(indices)
            if any(type(value) is not int for value in indices_tuple):
                raise SampleIdentityMismatch('report sample identities must be integers')
            if indices_tuple != task.indices:
                raise SampleIdentityMismatch(
                    f'report for slot {slot} carries sample identities '
                    f'{indices_tuple} but plan expects {task.indices}')
        if examples is None:
            examples_value = len(indices_tuple)
        else:
            if type(examples) is not int or examples < 0:
                raise ValueError('examples must be a nonnegative integer')
            examples_value = examples
        if examples_value != len(indices_tuple):
            raise SampleIdentityMismatch('reported example count disagrees with sample identities')
        if len(gradient_tuple) != self.plan.dimension:
            raise SampleIdentityMismatch('gradient dimension disagrees with the window model')

        outcome, stored = self.store.record_report(
            token=token, gradient=gradient_tuple, indices=indices_tuple,
            examples=examples_value, node_id=node_id or grant['node_id'],
            report_id=report_id)
        return Contribution(
            window_id=stored['window_id'], slot=stored['slot'], gradient=stored['gradient'],
            indices=stored['indices'], examples=stored['examples'], node_id=stored['node_id'],
            report_id=stored['report_id'], duplicate=(outcome == 'duplicate'))
    submit_report = report
    submit = report
    receive = report
    report_contribution = report

    # ------------------------------------------------------------------ commit

    def commit(self, *, checkpoint_store=None):
        """Commit the complete window once and return a :class:`CommitOutcome`.

        Aggregation and the optimizer transition run in canonical slot order,
        reproducing serial training exactly.  A repeated commit replays the
        durable committed state instead of applying a second update.

        If ``checkpoint_store`` is a :class:`~stepjournal.CheckpointStore`, the
        committed run is also published there and the destination path is
        attached to the outcome as ``checkpoint_path``.
        """
        self._ensure_active()
        row = self.store.fetch_window(self.window_id)
        if row['status'] == 'committed':
            snapshot = self.store.get_committed_snapshot(self.window_id)
            run = self._run_from_snapshot(snapshot)
            contributions = self.contributions()
            gradients = {item.slot: item.gradient for item in contributions}
            accumulator = accumulate_contributions(self.plan, gradients)
            outcome = self._outcome(run, accumulator.gradient, replayed=True)
        else:
            missing = self.missing_slots()
            if missing:
                raise WindowIncomplete(self.window_id, missing)
            contributions = self.contributions()
            gradients = {item.slot: item.gradient for item in contributions}
            accumulator = accumulate_contributions(self.plan, gradients)
            state = finalize_window_state(self.plan, accumulator, self.config)
            run = build_committed_run(self.dataset, self.config, self.plan, state)
            self.store.mark_committed(self.window_id, encode(run.snapshot()))
            outcome = self._outcome(run, accumulator.gradient, replayed=False)

        if checkpoint_store is not None:
            outcome = replace(outcome, checkpoint_path=checkpoint_store.save(run))
        return outcome

    finish = commit
    complete = commit

    def next_window(self, *, window_id=None):
        """Open the following window from this committed window's run."""
        if self.status != 'committed':
            raise HandoffError('only a committed window can be followed by the next window')
        snapshot = self.store.get_committed_snapshot(self.window_id)
        run = self._run_from_snapshot(snapshot)
        return WindowHandoff.create(run, self.store, window_id=window_id)

    def _run_from_snapshot(self, snapshot):
        from .restore import restore_run
        from .engine import TrainingRun

        return restore_run(TrainingRun(self.dataset, self.config), snapshot)

    def _outcome(self, run, raw_gradient, *, replayed):
        sequence = self.plan.sample_sequence
        counts = {}
        for index in sequence:
            counts[index] = counts.get(index, 0) + 1
        outcome = CommitOutcome(
            window_id=self.window_id, seq=self.plan.seq, run=run,
            gradient=tuple(raw_gradient), sample_sequence=sequence,
            slot_examples=tuple(task.examples for task in self.plan.tasks),
            sample_counts=dict(sorted(counts.items())), replayed=replayed)
        return outcome

    @staticmethod
    def _token_of(authorization):
        if isinstance(authorization, str):
            return authorization
        token = getattr(authorization, 'token', None)
        if isinstance(token, str):
            return token
        raise AuthorizationInvalid('authorization must be a token string or Assignment')

    @staticmethod
    def _validate_gradient(gradient):
        if isinstance(gradient, (str, bytes)) or not isinstance(gradient, (list, tuple)):
            raise SampleIdentityMismatch('gradient must be a vector of numbers')
        values = []
        for value in gradient:
            if isinstance(value, bool) or type(value) not in (float, int) or not isfinite(value):
                raise SampleIdentityMismatch('gradient must contain finite numbers')
            values.append(float(value))
        return tuple(values)


class WindowWorker:
    """Tiny node-side helper: claim a slot, compute its gradient, report it."""

    def __init__(self, coordinator, node_id, dataset=None):
        self.coordinator = coordinator
        self.node_id = node_id
        self.dataset = dataset if dataset is not None else coordinator.dataset

    def claim(self):
        return self.coordinator.claim(node_id=self.node_id)

    def compute(self, assignment):
        return assignment.compute_gradient(self.dataset)

    def submit(self, assignment, gradient, **kwargs):
        return self.coordinator.report(assignment, gradient, node_id=self.node_id, **kwargs)

    def run_one(self, **kwargs):
        assignment = self.claim()
        if assignment is None:
            return None
        gradient = self.compute(assignment)
        return self.submit(assignment, gradient, **kwargs)


# Descriptive aliases for alternative coordination vocabulary.
HandoffCoordinator = WindowHandoff
WindowCoordinator = WindowHandoff
HandoffSession = WindowHandoff
WindowJournal = WindowHandoff
Handoff = WindowHandoff
Window = WindowHandoff
HandoffManager = WindowHandoff
WindowManager = WindowHandoff
HandoffStoreAlias = HandoffStore
WindowStore = HandoffStore
WindowLedger = HandoffStore
HandoffLedger = HandoffStore
Grant = Assignment
Task = TaskPlan
StaleAuthorization = AuthorizationRevoked
InvalidToken = AuthorizationInvalid
DuplicateReport = DuplicateContribution
WindowNotComplete = WindowIncomplete
TaskAlreadyConfirmed = TaskConfirmed
