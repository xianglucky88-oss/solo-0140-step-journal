"""Shared integer release budgets for checkpoint branches.

Branches that share a regression checkpoint draw from one integer budget pool.
Publishing a complete window and decrementing the pool happen in one database
transaction, so after a restart either both took effect or neither did.
Requests are idempotent: re-sending the same request returns the original
receipt, while reusing its identifier for another window or branch is rejected.
Receipts and balances only expose counts and digests, never losses, records,
subject gradients or noise.
"""

import re
from dataclasses import dataclass


NAME = re.compile(r'[a-zA-Z0-9][a-zA-Z0-9_.-]{0,63}')
REQUEST = re.compile(r'[A-Za-z0-9._-]{1,128}')


class BudgetRejected(ValueError):
    """The release cannot consume the shared budget."""


class RequestReused(ValueError):
    """The request identifier already belongs to a different window or branch."""


@dataclass(frozen=True)
class Receipt:
    request_id: str
    branch: str
    pool: str
    window: int
    revision: int
    digest: str
    remaining: int

    @classmethod
    def from_row(cls, row):
        request_id, branch, pool, window, revision, digest, remaining = row
        return cls(request_id, branch, pool, window, revision, digest, remaining)


def _valid_name(value, label):
    if not isinstance(value, str) or not NAME.fullmatch(value):
        raise ValueError(f'invalid {label} name')
    return value


def _valid_request(request_id):
    if not isinstance(request_id, str) or not REQUEST.fullmatch(request_id):
        raise ValueError('invalid request identifier')
    return request_id


class ReleaseLedger:
    """Budget pools, branch bindings and idempotent release receipts."""

    SCHEMA = '''
        CREATE TABLE IF NOT EXISTS release_budget (
            pool TEXT PRIMARY KEY,
            balance INTEGER NOT NULL CHECK (balance >= 0));
        CREATE TABLE IF NOT EXISTS release_binding (
            branch TEXT PRIMARY KEY,
            pool TEXT NOT NULL REFERENCES release_budget(pool));
        CREATE TABLE IF NOT EXISTS release_receipt (
            request_id TEXT PRIMARY KEY,
            branch TEXT NOT NULL,
            pool TEXT NOT NULL,
            window INTEGER NOT NULL CHECK (window >= 1),
            revision INTEGER NOT NULL,
            digest TEXT NOT NULL,
            remaining INTEGER NOT NULL CHECK (remaining >= 0));
    '''

    def __init__(self, db, *, ensure_schema=False):
        self.db = db
        # executescript commits any active transaction, so DDL only runs once at
        # store construction, never inside a record/release write transaction.
        if ensure_schema:
            db.executescript(self.SCHEMA)

    def create_pool(self, pool, allowance):
        pool = _valid_name(pool, 'budget pool')
        if type(allowance) is not int or allowance < 0:
            raise ValueError('allowance must be a nonnegative integer')
        self.db.execute('INSERT INTO release_budget(pool, balance) VALUES (?, ?)', (pool, allowance))
        return pool

    def balance(self, pool):
        _valid_name(pool, 'budget pool')
        row = self.db.execute('SELECT balance FROM release_budget WHERE pool=?', (pool,)).fetchone()
        if row is None:
            raise ValueError(f'unknown budget pool: {pool}')
        return row[0]

    def refill(self, pool, amount):
        if type(amount) is not int or amount < 0:
            raise ValueError('refill amount must be a nonnegative integer')
        current = self.balance(pool)
        balance = current + amount
        self.db.execute('UPDATE release_budget SET balance=? WHERE pool=?', (balance, pool))
        return balance

    def pool_of(self, branch):
        row = self.db.execute('SELECT pool FROM release_binding WHERE branch=?', (branch,)).fetchone()
        return row[0] if row else None

    def bind(self, branch, pool):
        _valid_name(branch, 'checkpoint branch')
        _valid_name(pool, 'budget pool')
        if self.db.execute('SELECT 1 FROM release_budget WHERE pool=?', (pool,)).fetchone() is None:
            raise ValueError(f'unknown budget pool: {pool}')
        existing = self.pool_of(branch)
        if existing is not None and existing != pool:
            raise BudgetRejected(f'branch {branch} already draws from pool {existing}')
        if existing is None:
            self.db.execute('INSERT INTO release_binding(branch, pool) VALUES (?, ?)', (branch, pool))
        return pool

    def receipt(self, request_id):
        _valid_request(request_id)
        row = self.db.execute(
            'SELECT request_id, branch, pool, window, revision, digest, remaining '
            'FROM release_receipt WHERE request_id=?', (request_id,)).fetchone()
        return Receipt.from_row(row) if row else None

    def charge(self, *, request_id, branch, pool, window, revision, digest):
        """Validate the idempotency key and decrement the shared integer pool once."""

        _valid_request(request_id)
        _valid_name(branch, 'checkpoint branch')
        _valid_name(pool, 'budget pool')
        if type(window) is not int or window < 1 or type(revision) is not int or revision < 1:
            raise ValueError('release window and revision must be positive integers')
        if not isinstance(digest, str) or not digest:
            raise ValueError('release digest is required')

        prior = self.receipt(request_id)
        if prior is not None:
            if (prior.branch, prior.pool, prior.window, prior.revision, prior.digest) != (
                    branch, pool, window, revision, digest):
                raise RequestReused(f'request {request_id} was already spent on another release')
            return prior

        row = self.db.execute('SELECT balance FROM release_budget WHERE pool=?', (pool,)).fetchone()
        if row is None:
            raise ValueError(f'unknown budget pool: {pool}')
        if row[0] <= 0:
            raise BudgetRejected(f'budget pool {pool} has no remaining allowance')

        self.bind(branch, pool)
        remaining = row[0] - 1
        self.db.execute('UPDATE release_budget SET balance=? WHERE pool=?', (remaining, pool))
        self.db.execute(
            'INSERT INTO release_receipt(request_id, branch, pool, window, revision, digest, remaining) '
            'VALUES (?, ?, ?, ?, ?, ?, ?)',
            (request_id, branch, pool, window, revision, digest, remaining))
        return Receipt(request_id, branch, pool, window, revision, digest, remaining)
