import hashlib
import sqlite3
from contextlib import contextmanager
from math import isfinite
from pathlib import Path

from ..json_codec import decode, encode
from .exceptions import UnknownModel


class ModelRegistry:
    """Content-addressed, immutable linear models backed by SQLite.

    A model id is the SHA-256 digest of the canonical (weights, bias) vector.
    Publishing a newer checkpoint never removes or changes a registered model,
    so batches keep predicting with the checkpoint chosen at creation time.
    """

    def __init__(self, path):
        self.path = Path(path)
        self.path.parent.mkdir(parents=True, exist_ok=True)
        db = self._connect()
        try:
            db.execute('PRAGMA journal_mode=WAL')
            db.executescript('''
                CREATE TABLE IF NOT EXISTS split_model (
                    model_id TEXT PRIMARY KEY,
                    dimension INTEGER NOT NULL,
                    payload BLOB NOT NULL,
                    created_at TEXT NOT NULL DEFAULT (strftime('%Y-%m-%dT%H:%M:%fZ', 'now')));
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

    @staticmethod
    def _vector(weights, bias):
        if isinstance(weights, (str, bytes)):
            raise ValueError('weights must be a numeric sequence')
        try:
            vector = tuple(float(x) for x in weights)
        except (TypeError, ValueError) as error:
            raise ValueError('weights must be a numeric sequence') from error
        if not vector or len(vector) > 64:
            raise ValueError('model must have between 1 and 64 feature weights')
        bias = float(bias)
        if any(not isfinite(x) for x in vector) or not isfinite(bias):
            raise ValueError('model parameters must be finite')
        return vector + (bias,)

    @classmethod
    def model_identity(cls, weights, bias):
        vector = cls._vector(weights, bias)
        return hashlib.sha256(encode(vector)).hexdigest()

    def register(self, weights, bias):
        """Register a model and return its stable content-addressed id."""
        vector = self._vector(weights, bias)
        model_id = hashlib.sha256(encode(vector)).hexdigest()
        with self._transaction(write=True) as db:
            db.execute('INSERT OR IGNORE INTO split_model(model_id, dimension, payload) VALUES (?, ?, ?)',
                       (model_id, len(vector) - 1, encode(vector)))
        return model_id

    def register_snapshot(self, snapshot):
        """Register the linear model stored in a Step Journal training snapshot."""
        if not isinstance(snapshot, dict) or 'state' not in snapshot or 'weights' not in snapshot['state']:
            raise ValueError('snapshot requires state.weights')
        weights = tuple(snapshot['state']['weights'])
        if len(weights) < 2:
            raise ValueError('snapshot model requires at least one feature weight and a bias')
        return self.register(weights[:-1], weights[-1])

    def get(self, model_id):
        """Return the stored (weights, bias) tuple for a registered model."""
        if type(model_id) is not str or not model_id:
            raise UnknownModel('invalid model id')
        with self._transaction() as db:
            row = db.execute('SELECT payload FROM split_model WHERE model_id=?', (model_id,)).fetchone()
        if row is None:
            raise UnknownModel(model_id)
        vector = tuple(decode(row[0]))
        return vector[:-1], vector[-1]

    def exists(self, model_id):
        try:
            self.get(model_id)
        except UnknownModel:
            return False
        return True

    def list_models(self):
        with self._transaction() as db:
            rows = db.execute('SELECT model_id, dimension, created_at FROM split_model ORDER BY model_id').fetchall()
        return tuple(dict(model_id=model_id, dimension=dimension, created_at=created_at)
                     for model_id, dimension, created_at in rows)
