"""Persistent slimmed lineage libraries and the one-shot slimming entry point."""

import hashlib
import os
import sqlite3
import threading
from contextlib import closing
from dataclasses import dataclass
from pathlib import Path

from .durability import sync_directory
from .json_codec import decode, encode
from .lineage import LineageStore
from .lineage_read import InvalidLineage, lineage_history
from .snapshots_delta import apply_snapshot_delta, digest_snapshot
from .slimming_plan import (
    HISTORY,
    MATERIALIZED,
    ORIGINAL,
    LibraryGraph,
    RevisionNotResumable,
    SlimPlan,
    SlimmingConflict,
    SlimmingError,
    check_max_reads,
    load_library_graph,
    plan_slimming,
)


_SLIM_SCHEMA = '''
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
    CREATE TABLE IF NOT EXISTS slim_revision (
        revision INTEGER PRIMARY KEY REFERENCES training_revision(revision),
        form TEXT NOT NULL,
        original_kind TEXT NOT NULL,
        payload_sha TEXT,
        payload_size INTEGER NOT NULL);
    CREATE TABLE IF NOT EXISTS slim_payload (
        sha256 TEXT PRIMARY KEY,
        size INTEGER NOT NULL,
        bytes BLOB NOT NULL);
    CREATE TABLE IF NOT EXISTS slim_meta (
        key TEXT PRIMARY KEY,
        value TEXT NOT NULL);
'''


@dataclass(frozen=True)
class SlimResume:
    """Observed result of resuming a revision through a slimmed library."""

    revision: int
    run: object
    reads: int
    chain: tuple[int, ...]
    read_limit: int | None
    within_limit: bool

    def to_dict(self):
        return {'revision': self.revision, 'reads': self.reads, 'chain': list(self.chain),
                'read_limit': self.read_limit, 'within_limit': self.within_limit}


def restore_slim_snapshot(db, revision, *, on_read=None):
    """Reconstruct one revision from a slimmed database.

    Exactly one payload artifact is counted per visited revision (the
    artifact actually decoded).  History-only revisions raise
    :class:`RevisionNotResumable`; corrupted content raises
    :class:`InvalidLineage`.
    """
    chain = []
    current = revision
    seen = set()
    while current is not None:
        if current in seen:
            raise InvalidLineage(f'invalid checkpoint ancestry at {current}')
        seen.add(current)
        row = db.execute(
            'SELECT r.revision, r.parent, r.batch, r.kind, r.digest, r.payload, s.form '
            'FROM training_revision r LEFT JOIN slim_revision s ON s.revision = r.revision '
            'WHERE r.revision = ?', (current,)).fetchone()
        if row is None:
            raise RevisionNotResumable(revision, reason='unknown_revision', missing=current)
        rev, parent, batch, kind, digest, payload, form = row
        if form is None:
            # Revisions committed after slimming carry their own payload and
            # have no planning row.
            form = ORIGINAL if payload else HISTORY
        if form == HISTORY or not payload:
            raise RevisionNotResumable(revision, reason='payload_dropped_by_slim', missing=rev)
        chain.append((rev, parent, batch, kind, digest, payload, form))
        if form == MATERIALIZED or kind == 'full':
            break
        current = parent

    if not chain or (chain[-1][3] != 'full' and chain[-1][6] != MATERIALIZED):
        raise RevisionNotResumable(revision, reason='missing_full_anchor')

    document = None
    reads = 0
    for sequence, _parent, batch, kind, digest, payload, form in reversed(chain):
        reads += 1
        if on_read is not None:
            on_read(sequence)
        try:
            content = decode(payload)
            full_like = form == MATERIALIZED or kind == 'full'
            document = content if full_like else apply_snapshot_delta(document, content)
            if document['state']['batches'] != batch or digest_snapshot(document) != digest:
                raise ValueError('slim checkpoint identity mismatch')
        except (ValueError, TypeError, KeyError, OverflowError) as exc:
            raise InvalidLineage(f'invalid slim checkpoint content at {sequence}') from exc
    return document, reads, tuple(item[0] for item in chain)


class SlimmedLineageStore(LineageStore):
    """A :class:`LineageStore` view over a published slimmed representation."""

    def __init__(self, path, plan=None):
        super().__init__(path)
        self._plan = plan
        self._stats_lock = threading.Lock()
        self._resume_calls = 0
        self._total_reads = 0
        self.last_reads = None
        self.read_limit = plan.max_reads if plan is not None else self._load_read_limit()

    def _load_read_limit(self):
        with closing(self._connect()) as db:
            row = db.execute('SELECT value FROM slim_meta WHERE key=?', ('read_limit',)).fetchone()
        return int(row[0]) if row else None

    @property
    def plan(self):
        return self._plan

    def read_stats(self):
        with self._stats_lock:
            return {'resume_calls': self._resume_calls, 'payload_reads': self._total_reads,
                    'last_reads': self.last_reads}

    def reset_read_stats(self):
        with self._stats_lock:
            self._resume_calls = 0
            self._total_reads = 0
            self.last_reads = None

    def resume_report(self, branch, dataset, config, *, revision=None, on_read=None):
        from .engine import TrainingRun

        events = []

        def counted(rev):
            events.append(rev)
            if on_read is not None:
                on_read(rev)

        with self._transaction() as db:
            head = self._head(db, branch)
            selected = self._reachable(db, head, revision)
            document, reads, chain = restore_slim_snapshot(db, selected, on_read=counted)
            run = TrainingRun.resume(dataset, config, document)
        with self._stats_lock:
            self._resume_calls += 1
            self._total_reads += reads
            self.last_reads = reads
        limit = self.read_limit
        return SlimResume(selected, run, reads, chain, limit, limit is None or reads <= limit)

    def resume(self, branch, dataset, config, *, revision=None, on_read=None):
        return self.resume_report(branch, dataset, config, revision=revision,
                                 on_read=on_read).run

    def history(self, branch):
        with self._transaction() as db:
            head = self._head(db, branch)
            rows = lineage_history(db, head)
            result = []
            for rev, parent, batch, kind, digest, payload in rows:
                meta = db.execute(
                    'SELECT form, original_kind, payload_size FROM slim_revision WHERE revision=?',
                    (rev,)).fetchone()
                if meta is not None:
                    form, original_kind, payload_size = meta
                else:
                    form = ORIGINAL if payload else HISTORY
                    original_kind, payload_size = kind, len(payload)
                result.append({
                    'revision': rev, 'parent': parent, 'batch': batch, 'kind': kind,
                    'digest': digest, 'bytes': len(payload),
                    'original_bytes': payload_size, 'original_kind': original_kind,
                    'form': form, 'resumable': form != HISTORY,
                })
            return tuple(result)

    def versions(self):
        with self._transaction() as db:
            return tuple(row[0] for row in db.execute(
                'SELECT revision FROM training_revision ORDER BY revision'))

    def ancestry(self, revision):
        """Return the parent walk from ``revision`` (target first)."""
        with self._transaction() as db:
            result = []
            current = revision
            seen = set()
            while current is not None:
                if current in seen:
                    raise InvalidLineage(f'cycle in ancestry at {current}')
                seen.add(current)
                row = db.execute('SELECT revision, parent FROM training_revision WHERE revision=?',
                                 (current,)).fetchone()
                if row is None:
                    raise RevisionNotResumable(revision, reason='unknown_revision', missing=current)
                result.append(row[0])
                current = row[1]
            return tuple(result)

    def revision_info(self, revision):
        with self._transaction() as db:
            row = db.execute(
                'SELECT r.revision, r.parent, r.batch, r.kind, r.digest, length(r.payload), '
                's.form, s.original_kind, s.payload_sha, s.payload_size '
                'FROM training_revision r LEFT JOIN slim_revision s ON s.revision=r.revision '
                'WHERE r.revision=?', (revision,)).fetchone()
        if row is None:
            raise RevisionNotResumable(revision, reason='unknown_revision')
        rev, parent, batch, kind, digest, payload_len, form, original_kind, sha, size = row
        if form is None:
            form = ORIGINAL if payload_len else HISTORY
            original_kind = kind
            size = payload_len
        return {'revision': rev, 'parent': parent, 'batch': batch, 'kind': kind,
                'digest': digest, 'bytes': payload_len, 'form': form,
                'original_kind': original_kind, 'payload_sha': sha,
                'payload_bytes': size if size is not None else payload_len,
                'ancestry': self.ancestry(revision), 'resumable': form != HISTORY}

    def is_resumable(self, revision, dataset=None, config=None):
        """Whether the revision has a complete retained recovery chain.

        With dataset/config supplied the full semantic resume is attempted;
        otherwise only the payload chain is checked.
        """
        if dataset is not None and config is not None:
            try:
                self._resume_revision(dataset, config, revision)
                return True
            except RevisionNotResumable:
                return False
        with self._transaction() as db:
            try:
                restore_slim_snapshot(db, revision)
            except RevisionNotResumable:
                return False
        return True

    def _resume_revision(self, dataset, config, revision):
        from .engine import TrainingRun

        with self._transaction() as db:
            document, reads, chain = restore_slim_snapshot(db, revision)
            run = TrainingRun.resume(dataset, config, document)
        with self._stats_lock:
            self._resume_calls += 1
            self._total_reads += reads
            self.last_reads = reads
        return run

    def library_bytes(self):
        """Actual payload accounting; identical shared payload counts once."""
        with self._transaction() as db:
            registry = db.execute('SELECT sha256, size FROM slim_payload').fetchall()
            if registry:
                distinct = sum(size for _sha, size in registry)
                portions = [{'sha256': sha, 'bytes': size} for sha, size in registry]
            else:
                contents = {}
                for (payload,) in db.execute('SELECT payload FROM training_revision'):
                    if payload:
                        contents.setdefault(payload, 0)
                        contents[payload] = len(payload)
                distinct = sum(contents.values())
                portions = [{'sha256': hashlib.sha256(payload).hexdigest(),
                             'bytes': size} for payload, size in contents.items()]
            per_revision = db.execute(
                'SELECT COALESCE(SUM(length(payload)), 0) FROM training_revision').fetchone()[0]
        return {'payload_bytes': distinct, 'per_revision_bytes': per_revision,
                'distinct_portions': len(portions), 'shared_saved_bytes': per_revision - distinct,
                'portions': tuple(sorted(portions, key=lambda item: -item['bytes']))}


@dataclass
class SlimmingResult:
    source_path: Path
    path: Path
    plan: SlimPlan
    store: SlimmedLineageStore

    @property
    def payload_bytes(self):
        return self.plan.payload_bytes

    @property
    def bytes(self):
        return self.plan.payload_bytes

    @property
    def total_bytes(self):
        return self.plan.payload_bytes

    @property
    def read_limit(self):
        return self.plan.max_reads

    @property
    def kept(self):
        return self.plan.retained

    @property
    def dropped(self):
        return self.plan.history_only

    @property
    def read_counts(self):
        return dict(self.plan.read_counts)

    def to_dict(self):
        return {'source_path': str(self.source_path), 'path': str(self.path),
                'plan': self.plan.to_dict(), 'library_bytes': self.store.library_bytes()}

    def __getitem__(self, key):
        if key in ('plan',):
            return self.plan
        if key in ('store',):
            return self.store
        if key in ('path',):
            return self.path
        if key in ('source_path',):
            return self.source_path
        if key in ('payload_bytes', 'bytes', 'total_bytes', 'library_bytes'):
            return self.plan.payload_bytes
        if key in ('read_limit', 'max_reads'):
            return self.plan.max_reads
        if key in ('read_counts',):
            return dict(self.plan.read_counts)
        if key in ('protected',):
            return self.plan.protected
        if key in ('required',):
            return self.plan.required
        if key in ('forms',):
            return dict(self.plan.forms)
        if key in ('kept', 'retained'):
            return self.plan.retained
        if key in ('dropped', 'history_only'):
            return self.plan.history_only
        if key in ('report', 'plan_dict'):
            return self.plan.to_dict()
        raise KeyError(key)

    def __getattr__(self, name):
        # Convenience: result.resume(...) / result.history(...) / ...
        return getattr(self.store, name)


def _chosen_payload(graph, rev, form):
    node = graph.nodes[rev]
    if form == ORIGINAL:
        return node.kind, node.payload
    if form == MATERIALIZED:
        return 'full', node.full_payload
    return node.kind, b''


def build_slim_store(graph, plan, destination):
    """Build, verify and atomically publish the slimmed database."""
    destination = Path(destination)
    destination.parent.mkdir(parents=True, exist_ok=True)
    temporary = destination.parent / f'.{destination.name}.slim-tmp-{os.getpid()}'
    if temporary.exists():
        temporary.unlink()
    db = sqlite3.connect(temporary)
    try:
        db.execute('PRAGMA foreign_keys=ON')
        db.executescript(_SLIM_SCHEMA)
        for rev in sorted(graph.nodes):
            node = graph.nodes[rev]
            kind, payload = _chosen_payload(graph, rev, plan.forms.get(rev, HISTORY))
            db.execute(
                'INSERT INTO training_revision(revision, parent, batch, kind, digest, payload) '
                'VALUES (?, ?, ?, ?, ?, ?)',
                (rev, node.parent, node.batch, kind, node.digest, payload))
        for name, head in graph.branches:
            db.execute('INSERT INTO training_branch(name, revision) VALUES (?, ?)', (name, head))

        contents = {}
        revision_meta = []
        for rev in sorted(graph.nodes):
            form = plan.forms.get(rev, HISTORY)
            node = graph.nodes[rev]
            _kind, payload = _chosen_payload(graph, rev, form)
            sha = None
            size = 0
            if form != HISTORY:
                sha = hashlib.sha256(payload).hexdigest()
                size = len(payload)
                contents.setdefault(sha, (size, payload))
            revision_meta.append((rev, form, node.kind, sha, size))
        db.executemany(
            'INSERT INTO slim_revision(revision, form, original_kind, payload_sha, payload_size) '
            'VALUES (?, ?, ?, ?, ?)', revision_meta)
        db.executemany('INSERT INTO slim_payload(sha256, size, bytes) VALUES (?, ?, ?)',
                       [(sha, size, payload) for sha, (size, payload) in contents.items()])
        db.execute('INSERT INTO slim_meta(key, value) VALUES (?, ?)',
                   ('plan', encode(plan.to_dict()).decode('ascii')))
        db.execute('INSERT INTO slim_meta(key, value) VALUES (?, ?)',
                   ('read_limit', str(plan.max_reads)))

        # Verify the not-yet-published database against every guarantee.
        for target in plan.protected:
            document, reads, chain = restore_slim_snapshot(db, target)
            if reads > plan.max_reads:
                raise SlimmingError(
                    f'published plan violates read limit at revision {target}: {reads}')
            if encode(document) != graph.nodes[target].full_payload:
                raise SlimmingError(f'slimmed revision {target} does not reconstruct its snapshot')
        for rev in plan.history_only:
            try:
                restore_slim_snapshot(db, rev)
            except RevisionNotResumable:
                pass
            else:
                raise SlimmingError(f'history-only revision {rev} unexpectedly retained a payload')
        for _name, head in graph.branches:
            restore_slim_snapshot(db, head)

        db.commit()
        db.close()
        with open(temporary, 'rb') as handle:
            os.fsync(handle.fileno())
        os.replace(temporary, destination)
        sync_directory(destination.parent)
    except BaseException:
        try:
            db.close()
        except Exception:
            pass
        try:
            temporary.unlink()
        except OSError:
            pass
        raise

    store = SlimmedLineageStore(destination, plan=plan)
    return store


def _resolve_budget(max_reads, aliases):
    values = [value for value in (max_reads, *aliases) if value is not None]
    if not values:
        raise TypeError('slimming requires max_reads: maximum payload portions read per recovery')
    if any(value != values[0] for value in values[1:]):
        raise ValueError('conflicting recovery read-limit options')
    return check_max_reads(values[0])


def _resolve_required(required, aliases):
    provided = [value for value in (required, *aliases) if value is not None]
    if not provided:
        return ()

    def normalize(value):
        if isinstance(value, (int, str)) and not isinstance(value, bool):
            return (value,)
        return tuple(value)

    normalized = [normalize(value) for value in provided]
    if any(candidate != normalized[0] for candidate in normalized[1:]):
        raise ValueError('conflicting required-version options')
    return normalized[0]


def slim_library(source, destination=None, *, max_reads=None, read_limit=None,
                 max_payload_reads=None, read_budget=None, max_artifacts=None,
                 limit=None, max_read=None, reads_limit=None, max_read_count=None,
                 required=None, required_revisions=None, must_resume=None,
                 keep_revisions=None, resumable=None, protect=None,
                 protected_versions=None, keep=None, keep_versions=None,
                 depth_limit=None, in_place=False):
    """Plan and publish a slimmed copy of a branching lineage library.

    ``max_reads`` is the maximum number of payload artifacts a single
    recovery may read for each protected version.  ``required`` lists
    revisions (or branch names) that must stay resumable; every branch head
    is protected automatically.  The source library is never modified in
    copy mode and remains fully readable.  Several naming aliases are
    accepted for the two tuning knobs.
    """
    budget = _resolve_budget(max_reads, (read_limit, max_payload_reads, read_budget,
                                          max_artifacts, limit, max_read, reads_limit,
                                          max_read_count))
    required_versions = _resolve_required(required, (required_revisions, must_resume,
                                                      keep_revisions, resumable, protect,
                                                      protected_versions, keep, keep_versions))

    if in_place:
        return slim_in_place(source, budget, required_versions, depth_limit=depth_limit)

    graph = load_library_graph(source, depth_limit=depth_limit)
    plan = plan_slimming(graph, max_reads=budget, required=required_versions)
    if destination is None:
        if graph.source_path is None:
            raise ValueError('destination is required when slimming an in-memory LibraryGraph')
        destination = Path(graph.source_path).parent / (Path(graph.source_path).name + '.slim')
    store = build_slim_store(graph, plan, destination)
    return SlimmingResult(Path(graph.source_path) if graph.source_path else Path(destination),
                          Path(destination), plan, store)


def plan_library_slim(source, *, max_reads=None, read_limit=None, max_payload_reads=None,
                      read_budget=None, max_artifacts=None, limit=None, max_read=None,
                      reads_limit=None, max_read_count=None, required=None,
                      required_revisions=None, must_resume=None, keep_revisions=None,
                      resumable=None, protect=None, protected_versions=None, keep=None,
                      keep_versions=None, depth_limit=None):
    """Load a library and return its optimal :class:`SlimPlan` without writing."""
    budget = _resolve_budget(max_reads, (read_limit, max_payload_reads, read_budget,
                                          max_artifacts, limit, max_read, reads_limit,
                                          max_read_count))
    required_versions = _resolve_required(required, (required_revisions, must_resume,
                                                      keep_revisions, resumable, protect,
                                                      protected_versions, keep, keep_versions))
    graph = load_library_graph(source, depth_limit=depth_limit)
    return plan_slimming(graph, max_reads=budget, required=required_versions)


def slim_in_place(source, max_reads, required=(), *, depth_limit=None):
    """Apply a slimming plan atomically to the source database itself.

    The plan is computed from a consistent read snapshot first; then a single
    ``BEGIN IMMEDIATE`` transaction performs the schema bookkeeping, payload
    changes and verification.  Transactional DDL (individual CREATE
    statements, never ``executescript``) keeps the write lock held until
    commit.  If a concurrent commit introduced a branch head whose chain would
    reference a payload the plan removed, verification fails and the whole
    transaction rolls back -- no published head can dangle.
    """
    if isinstance(source, LibraryGraph):
        raise SlimmingError('in-place slimming requires a LineageStore or database path')
    path = Path(getattr(source, 'path', source))
    configured_depth = getattr(source, 'max_delta_depth', 8)
    limit = configured_depth if depth_limit is None else depth_limit

    graph = load_library_graph(path, depth_limit=limit)
    plan = plan_slimming(graph, max_reads=max_reads, required=required)

    # Autocommit connection: transaction boundaries are explicit so that
    # DDL and mutations share one atomic transaction.
    db = sqlite3.connect(path, timeout=10, isolation_level=None)
    try:
        db.execute('PRAGMA foreign_keys=ON')
        db.execute('BEGIN IMMEDIATE')
        for ddl in (
            '''CREATE TABLE IF NOT EXISTS slim_revision (
                revision INTEGER PRIMARY KEY REFERENCES training_revision(revision),
                form TEXT NOT NULL, original_kind TEXT NOT NULL,
                payload_sha TEXT, payload_size INTEGER NOT NULL)''',
            '''CREATE TABLE IF NOT EXISTS slim_payload (
                sha256 TEXT PRIMARY KEY, size INTEGER NOT NULL, bytes BLOB NOT NULL)''',
            '''CREATE TABLE IF NOT EXISTS slim_meta (key TEXT PRIMARY KEY, value TEXT NOT NULL)''',
        ):
            db.execute(ddl)

        contents = {}
        for rev in sorted(graph.nodes):
            form = plan.forms.get(rev, HISTORY)
            node = graph.nodes[rev]
            kind, payload = _chosen_payload(graph, rev, form)
            db.execute('UPDATE training_revision SET kind=?, payload=? WHERE revision=?',
                       (kind, payload, rev))
            sha = None
            size = 0
            if form != HISTORY:
                sha = hashlib.sha256(payload).hexdigest()
                size = len(payload)
                contents.setdefault(sha, (size, payload))
            db.execute(
                'INSERT OR REPLACE INTO slim_revision(revision, form, original_kind, '
                'payload_sha, payload_size) VALUES (?, ?, ?, ?, ?)',
                (rev, form, node.kind, sha, size))
        db.execute('DELETE FROM slim_payload')
        db.executemany('INSERT INTO slim_payload(sha256, size, bytes) VALUES (?, ?, ?)',
                       [(sha, size, payload) for sha, (size, payload) in contents.items()])
        db.execute('INSERT OR REPLACE INTO slim_meta(key, value) VALUES (?, ?)',
                   ('plan', encode(plan.to_dict()).decode('ascii')))
        db.execute('INSERT OR REPLACE INTO slim_meta(key, value) VALUES (?, ?)',
                   ('read_limit', str(plan.max_reads)))

        # Verify every CURRENT branch head against the mutated rows.  Heads
        # present in the planned snapshot additionally get the read-cap and
        # exact-snapshot checks; heads that arrived via a concurrent commit
        # only need a complete, digest-valid chain (the atomicity clause).
        current_branches = tuple(db.execute('SELECT name, revision FROM training_branch'))
        for _name, head in current_branches:
            document, reads, _chain = restore_slim_snapshot(db, head)
            if head in graph.nodes:
                if reads > plan.max_reads and head in plan.protected:
                    raise SlimmingConflict(
                        f'in-place slim would breach read limit at protected head {head}')
                if encode(document) != graph.nodes[head].full_payload:
                    raise SlimmingConflict(f'in-place slim would break head {head}')
        for target in plan.protected:
            restore_slim_snapshot(db, target)

        db.execute('COMMIT')
    except BaseException:
        try:
            db.execute('ROLLBACK')
        except sqlite3.Error:
            pass
        raise
    finally:
        db.close()

    slim_store = SlimmedLineageStore(path, plan=plan)
    return SlimmingResult(path, path, plan, slim_store)
