import re
import secrets
import sqlite3
from contextlib import contextmanager
from math import fsum
from pathlib import Path

from ..json_codec import decode, encode
from .commitments import canonical_number
from .exceptions import BatchConflict, BatchError, UnknownBatch
from .registry import ModelRegistry

_ID = re.compile(r'[A-Za-z0-9_-]{1,128}')
_HEX64 = re.compile(r'[0-9a-f]{64}')


def _identifier(value, label):
    if not isinstance(value, str) or not _ID.fullmatch(value):
        raise BatchError(f'invalid {label}: {value!r}')
    return value


class SplitPredictionService:
    """Coordinator for split linear-regression prediction batches.

    Collection endpoints keep raw features locally and submit only a partial
    dot product plus per-feature commitments. All state is journaled in
    SQLite, so an interrupted batch continues after a process restart and
    confirmed results remain queryable by observation id.
    """

    def __init__(self, path, registry=None):
        self.path = Path(path)
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self.registry = registry if registry is not None else ModelRegistry(str(self.path))
        db = self._connect()
        try:
            db.execute('PRAGMA journal_mode=WAL')
            db.executescript('''
                CREATE TABLE IF NOT EXISTS split_batch (
                    batch_id TEXT PRIMARY KEY,
                    model_id TEXT NOT NULL,
                    dimension INTEGER NOT NULL,
                    ownership TEXT,
                    status TEXT NOT NULL DEFAULT 'open' CHECK (status IN ('open', 'closed')),
                    created_at TEXT NOT NULL DEFAULT (strftime('%Y-%m-%dT%H:%M:%fZ', 'now')),
                    closed_at TEXT);
                CREATE TABLE IF NOT EXISTS split_observation (
                    batch_id TEXT NOT NULL,
                    observation_id TEXT NOT NULL,
                    PRIMARY KEY (batch_id, observation_id));
                CREATE TABLE IF NOT EXISTS split_submission (
                    batch_id TEXT NOT NULL,
                    observation_id TEXT NOT NULL,
                    endpoint_id TEXT NOT NULL,
                    partial_sum REAL NOT NULL,
                    payload BLOB NOT NULL,
                    PRIMARY KEY (batch_id, observation_id, endpoint_id));
                CREATE TABLE IF NOT EXISTS split_commitment (
                    batch_id TEXT NOT NULL,
                    observation_id TEXT NOT NULL,
                    feature_index INTEGER NOT NULL,
                    endpoint_id TEXT NOT NULL,
                    role TEXT NOT NULL CHECK (role IN ('owner', 'verify')),
                    digest TEXT NOT NULL,
                    PRIMARY KEY (batch_id, observation_id, feature_index, endpoint_id));
                CREATE TABLE IF NOT EXISTS split_conflict (
                    batch_id TEXT NOT NULL,
                    observation_id TEXT NOT NULL,
                    feature_index INTEGER NOT NULL,
                    endpoint_id TEXT NOT NULL,
                    reason TEXT NOT NULL,
                    detail TEXT NOT NULL,
                    PRIMARY KEY (batch_id, observation_id, feature_index, endpoint_id));
                CREATE TABLE IF NOT EXISTS split_result (
                    batch_id TEXT NOT NULL,
                    observation_id TEXT NOT NULL,
                    status TEXT NOT NULL,
                    prediction REAL,
                    missing TEXT NOT NULL,
                    conflicts TEXT NOT NULL,
                    PRIMARY KEY (batch_id, observation_id));
                CREATE INDEX IF NOT EXISTS split_commitment_observation
                    ON split_commitment(batch_id, observation_id, feature_index);
            ''')
        finally:
            db.close()

    def _connect(self):
        db = sqlite3.connect(self.path, timeout=30)
        db.execute('PRAGMA foreign_keys=ON')
        return db

    @contextmanager
    def _transaction(self, write=False):
        db = self._connect()
        try:
            db.execute('BEGIN IMMEDIATE' if write else 'BEGIN')
            yield db
            db.commit()
        except Exception:
            db.rollback()
            raise
        finally:
            db.close()

    # ------------------------------------------------------------------ batch

    def create_batch(self, model_id, *, batch_id=None, owners=None, observations=None):
        """Open a batch pinned to one registered checkpoint."""
        _identifier(model_id, 'model id')
        weights, _ = self.registry.get(model_id)
        dimension = len(weights)
        if batch_id is None:
            batch_id = 'b_' + secrets.token_hex(16)
        _identifier(batch_id, 'batch id')
        ownership = None
        if owners is not None:
            if not isinstance(owners, dict) or not owners:
                raise BatchError('owners must be a non-empty endpoint -> feature-index mapping')
            ownership = {}
            covered = set()
            for endpoint, indices in owners.items():
                _identifier(endpoint, 'endpoint id')
                if isinstance(indices, int):
                    indices = (indices,)
                if not indices:
                    raise BatchError(f'endpoint {endpoint} owns no features')
                cleaned = []
                for index in indices:
                    if type(index) is not int or not 0 <= index < dimension:
                        raise BatchError(f'feature index {index!r} outside model dimension {dimension}')
                    if index in covered:
                        raise BatchError(f'feature {index} assigned to more than one endpoint')
                    covered.add(index)
                    cleaned.append(index)
                ownership[endpoint] = sorted(cleaned)
            if covered != set(range(dimension)):
                raise BatchError('owner map must partition every model feature exactly once')
        if observations is not None:
            if not observations:
                raise BatchError('observation list must be non-empty')
            observation_ids = [_identifier(str(obs), 'observation id') for obs in observations]
            if len(set(observation_ids)) != len(observation_ids):
                raise BatchError('duplicate observation ids in batch declaration')
        else:
            observation_ids = None
        with self._transaction(write=True) as db:
            try:
                db.execute('INSERT INTO split_batch(batch_id, model_id, dimension, ownership) VALUES (?, ?, ?, ?)',
                           (batch_id, model_id, dimension, encode(ownership) if ownership is not None else None))
            except sqlite3.IntegrityError as error:
                raise BatchError(f'batch already exists: {batch_id}') from error
            if observation_ids:
                db.executemany('INSERT INTO split_observation(batch_id, observation_id) VALUES (?, ?)',
                               ((batch_id, obs) for obs in observation_ids))
        return self.batch_info(batch_id)

    def _batch_row(self, db, batch_id):
        row = db.execute('SELECT model_id, dimension, ownership, status FROM split_batch WHERE batch_id=?',
                         (batch_id,)).fetchone()
        if row is None:
            raise UnknownBatch(batch_id)
        return row

    def batch_info(self, batch_id):
        with self._transaction() as db:
            row = self._batch_row(db, _identifier(batch_id, 'batch id'))
            model_id, dimension, raw_ownership, status = row
            declared = [r[0] for r in db.execute(
                'SELECT observation_id FROM split_observation WHERE batch_id=? ORDER BY rowid', (batch_id,))]
        return {'batch_id': batch_id, 'model_id': model_id, 'dimension': dimension,
                'owners': decode(raw_ownership) if raw_ownership is not None else None,
                'status': status, 'observations': tuple(declared)}

    # ------------------------------------------------------------- submission

    def _submit(self, db, batch_id, endpoint_id, observation_id, payload):
        batch_id = _identifier(batch_id, 'batch id')
        endpoint_id = _identifier(endpoint_id, 'endpoint id')
        observation_id = _identifier(observation_id, 'observation id')
        try:
            partial_sum, roles, digests = self._validate_payload(payload)
        except (TypeError, ValueError) as error:
            raise BatchError(str(error)) from error
        model_id, dimension, raw_ownership, status = self._batch_row(db, batch_id)
        if status != 'open':
            raise BatchError(f'batch {batch_id} is closed')
        ownership = decode(raw_ownership) if raw_ownership is not None else None
        self._check_scope(ownership, endpoint_id, roles, dimension)
        prior = db.execute(
            'SELECT payload FROM split_submission WHERE batch_id=? AND observation_id=? AND endpoint_id=?',
            (batch_id, observation_id, endpoint_id)).fetchone()
        canonical = encode({'partial_sum': canonical_number(partial_sum), 'roles': roles, 'digests': digests})
        if prior is not None and prior[0] == canonical:
            receipt = self._receipt(db, batch_id, observation_id, endpoint_id, replay=True)
            db.execute('INSERT OR IGNORE INTO split_observation(batch_id, observation_id) VALUES (?, ?)',
                       (batch_id, observation_id))
            return receipt, None
        # Validate commitments inside a savepoint: rejected claims are
        # rolled back, while the durable dispute row stays committed with
        # the rest of the batch state. The exception is re-raised only
        # after the outer transaction commits.
        db.execute('SAVEPOINT submit_claim')
        try:
            self._store_commitments(db, batch_id, observation_id, endpoint_id, roles, digests, ownership)
            failure = None
        except BatchConflict as error:
            failure = error
            db.execute('ROLLBACK TO SAVEPOINT submit_claim')
        if failure is not None:
            db.execute('INSERT OR IGNORE INTO split_conflict VALUES (?, ?, ?, ?, ?, ?)',
                       (batch_id, observation_id, failure.feature_index, endpoint_id,
                        failure.reason, str(failure)))
            db.execute('RELEASE SAVEPOINT submit_claim')
            return None, failure
        if prior is not None:
            db.execute('ROLLBACK TO SAVEPOINT submit_claim')
            mismatch = BatchConflict(
                f'{endpoint_id} already submitted observation {observation_id} with other data',
                feature_index=-1, reason='resubmission_mismatch')
            db.execute('INSERT OR IGNORE INTO split_conflict VALUES (?, ?, ?, ?, ?, ?)',
                       (batch_id, observation_id, -1, endpoint_id, 'resubmission_mismatch', str(mismatch)))
            db.execute('RELEASE SAVEPOINT submit_claim')
            return None, mismatch
        db.execute('INSERT INTO split_submission VALUES (?, ?, ?, ?, ?)',
                   (batch_id, observation_id, endpoint_id, canonical_number(partial_sum), canonical))
        db.execute('RELEASE SAVEPOINT submit_claim')
        db.execute('INSERT OR IGNORE INTO split_observation(batch_id, observation_id) VALUES (?, ?)',
                   (batch_id, observation_id))
        return self._receipt(db, batch_id, observation_id, endpoint_id, replay=False), None

    def submit(self, batch_id, endpoint_id, observation_id, payload):
        """Accept one endpoint's contribution for one observation.

        Raw feature values never appear here: the payload carries the local
        partial dot product and per-feature SHA-256 commitments. The call is
        idempotent; replaying an identical payload returns the same receipt.
        """
        with self._transaction(write=True) as db:
            receipt, failure = self._submit(db, batch_id, endpoint_id, observation_id, payload)
        if failure is not None:
            raise failure
        return receipt

    def _validate_payload(self, payload):
        if not isinstance(payload, dict):
            raise BatchError('payload must be an object')
        partial_sum = payload.get('partial_sum')
        partial_sum = canonical_number(partial_sum)
        roles = payload.get('roles')
        digests = payload.get('digests')
        if not isinstance(roles, dict) or not isinstance(digests, dict) or not digests:
            raise BatchError('payload requires non-empty roles and digests mappings')
        normalized_roles, normalized_digests = {}, {}
        for raw_index, digest in digests.items():
            try:
                index = int(raw_index)
            except (TypeError, ValueError) as error:
                raise BatchError(f'feature index must be an integer: {raw_index!r}') from error
            if str(index) != str(raw_index).strip() or index < 0:
                raise BatchError(f'feature index must be a nonnegative integer: {raw_index!r}')
            if index in normalized_digests:
                raise BatchError(f'duplicate feature index {index}')
            if not isinstance(digest, str) or not _HEX64.fullmatch(digest):
                raise BatchError(f'digest for feature {index} must be 64 lowercase hex characters')
            role = roles.get(str(index), roles.get(index))
            if role not in ('owner', 'verify'):
                raise BatchError(f'role for feature {index} must be owner or verify')
            normalized_roles[index], normalized_digests[index] = role, digest
        if set(roles) - {str(i) for i in normalized_roles}:
            raise BatchError('roles contains indices absent from digests')
        return partial_sum, normalized_roles, normalized_digests

    @staticmethod
    def _check_scope(ownership, endpoint_id, roles, dimension):
        if any(index >= dimension for index in roles):
            raise BatchError('payload references a feature outside the model dimension')
        if ownership is None:
            return
        allowed = set(ownership.get(endpoint_id, ()))
        verify_only = all(role == 'verify' for role in roles.values())
        if not allowed and not verify_only:
            raise BatchError(f'endpoint {endpoint_id} is not registered on this batch')
        for index, role in roles.items():
            if role == 'owner' and index not in allowed:
                raise BatchError(f'feature {index} is owned by another endpoint')

    def _store_commitments(self, db, batch_id, observation_id, endpoint_id, roles, digests, ownership):
        rows = db.execute(
            'SELECT feature_index, endpoint_id, role, digest FROM split_commitment WHERE batch_id=? AND observation_id=?',
            (batch_id, observation_id)).fetchall()
        claimed = {index: owner for index, owner, role, _ in rows if role == 'owner'}
        for index, digest in sorted(digests.items()):
            role = roles[index]
            for other_index, other_endpoint, other_role, other_digest in rows:
                if other_index != index:
                    continue
                if other_digest != digest:
                    detail = f'{endpoint_id}:{digest[:12]} != {other_endpoint}:{other_digest[:12]}'
                    raise BatchConflict(
                        f'conflicting measurements for feature {index} of observation {observation_id}: {detail}',
                        feature_index=index, reason='commitment_mismatch')
            if ownership is None and role == 'owner':
                if index in claimed:
                    raise BatchConflict(
                        f'{endpoint_id} and {claimed[index]} both claim feature {index}',
                        feature_index=index, reason='ownership_overlap')
                claimed[index] = endpoint_id
            db.execute('INSERT OR IGNORE INTO split_commitment VALUES (?, ?, ?, ?, ?, ?)',
                       (batch_id, observation_id, index, endpoint_id, role, digest))

    def _receipt(self, db, batch_id, observation_id, endpoint_id, *, replay):
        conflicts = db.execute(
            'SELECT feature_index, reason, detail FROM split_conflict WHERE batch_id=? AND observation_id=? ORDER BY rowid',
            (batch_id, observation_id)).fetchall()
        return {'batch_id': batch_id, 'observation_id': observation_id, 'endpoint_id': endpoint_id,
                'accepted': True, 'replay': replay,
                'open_conflicts': tuple(dict(feature_index=index, reason=reason, detail=detail)
                                        for index, reason, detail in conflicts)}

    # --------------------------------------------------------------- closing

    def close_batch(self, batch_id):
        """Finalize every observation: predicted, missing_data or data_conflict."""
        batch_id = _identifier(batch_id, 'batch id')
        with self._transaction(write=True) as db:
            model_id, dimension, raw_ownership, status = self._batch_row(db, batch_id)
            if status == 'closed':
                return self._batch_summary(db, batch_id)
            _, bias = self.registry.get(model_id)
            observations = [r[0] for r in db.execute(
                'SELECT observation_id FROM split_observation WHERE batch_id=? ORDER BY rowid', (batch_id,))]
            for observation_id in observations:
                self._finalize_observation(db, batch_id, observation_id, dimension, bias)
            db.execute("UPDATE split_batch SET status='closed', closed_at=strftime('%Y-%m-%dT%H:%M:%fZ','now') "
                       'WHERE batch_id=?', (batch_id,))
            return self._batch_summary(db, batch_id)

    def _finalize_observation(self, db, batch_id, observation_id, dimension, bias):
        conflicts = db.execute(
            'SELECT DISTINCT feature_index FROM split_conflict WHERE batch_id=? AND observation_id=?',
            (batch_id, observation_id)).fetchall()
        conflict_indices = sorted(index for (index,) in conflicts if index >= 0)
        # Ownership is established per observation by the owner commitments
        # actually received; the batch-level owner map only scopes submissions.
        owners = {}
        for index, endpoint in db.execute(
                'SELECT feature_index, endpoint_id FROM split_commitment '
                "WHERE batch_id=? AND observation_id=? AND role='owner'",
                (batch_id, observation_id)):
            owners[index] = endpoint
        missing = sorted(set(range(dimension)) - set(owners))
        if conflict_indices:
            result_status = 'data_conflict'
            prediction = None
        elif missing:
            result_status = 'missing_data'
            prediction = None
        else:
            result_status = 'predicted'
            partials = [row[0] for row in db.execute(
                'SELECT partial_sum FROM split_submission WHERE batch_id=? AND observation_id=?',
                (batch_id, observation_id))]
            prediction = fsum(partials) + bias
        db.execute('INSERT OR REPLACE INTO split_result VALUES (?, ?, ?, ?, ?, ?)',
                   (batch_id, observation_id, result_status, prediction, encode(missing), encode(conflict_indices)))

    def _batch_summary(self, db, batch_id):
        model_id, dimension, raw_ownership, status = self._batch_row(db, batch_id)
        results = [self._result_row(row) for row in db.execute(
            'SELECT observation_id, status, prediction, missing, conflicts FROM split_result '
            'WHERE batch_id=? ORDER BY rowid', (batch_id,))]
        return {'batch_id': batch_id, 'model_id': model_id, 'dimension': dimension,
                'owners': decode(raw_ownership) if raw_ownership is not None else None,
                'status': status, 'results': tuple(results)}

    @staticmethod
    def _result_row(row):
        observation_id, status, prediction, missing, conflicts = row
        return {'observation_id': observation_id, 'status': status, 'prediction': prediction,
                'missing_features': tuple(decode(missing)), 'conflict_features': tuple(decode(conflicts))}

    # ----------------------------------------------------------------- query

    def get_result(self, batch_id, observation_id):
        batch_id = _identifier(batch_id, 'batch id')
        observation_id = _identifier(observation_id, 'observation id')
        with self._transaction() as db:
            self._batch_row(db, batch_id)
            row = db.execute(
                'SELECT observation_id, status, prediction, missing, conflicts FROM split_result '
                'WHERE batch_id=? AND observation_id=?', (batch_id, observation_id)).fetchone()
        if row is None:
            raise UnknownBatch(f'observation {observation_id} has no confirmed result in batch {batch_id}')
        return self._result_row(row)

    def list_results(self, batch_id):
        batch_id = _identifier(batch_id, 'batch id')
        with self._transaction() as db:
            self._batch_row(db, batch_id)
            rows = db.execute(
                'SELECT observation_id, status, prediction, missing, conflicts FROM split_result '
                'WHERE batch_id=? ORDER BY rowid', (batch_id,)).fetchall()
        return tuple(self._result_row(row) for row in rows)

    def list_batches(self):
        with self._transaction() as db:
            rows = db.execute('SELECT batch_id, model_id, dimension, ownership, status FROM split_batch ORDER BY rowid')
            return tuple({'batch_id': batch_id, 'model_id': model_id, 'dimension': dimension,
                          'owners': decode(ownership) if ownership is not None else None, 'status': status}
                         for batch_id, model_id, dimension, ownership, status in rows)

    def conflicts(self, batch_id, observation_id=None):
        batch_id = _identifier(batch_id, 'batch id')
        with self._transaction() as db:
            self._batch_row(db, batch_id)
            if observation_id is None:
                rows = db.execute(
                    'SELECT observation_id, feature_index, endpoint_id, reason, detail FROM split_conflict '
                    'WHERE batch_id=? ORDER BY rowid', (batch_id,)).fetchall()
            else:
                rows = db.execute(
                    'SELECT observation_id, feature_index, endpoint_id, reason, detail FROM split_conflict '
                    'WHERE batch_id=? AND observation_id=? ORDER BY rowid',
                    (batch_id, _identifier(observation_id, 'observation id'))).fetchall()
        return tuple(dict(observation_id=obs, feature_index=index, endpoint_id=endpoint, reason=reason, detail=detail)
                     for obs, index, endpoint, reason, detail in rows)
