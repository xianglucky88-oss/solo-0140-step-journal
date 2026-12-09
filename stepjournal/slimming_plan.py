"""Slimming planning for the branching checkpoint library.

The planner treats every revision as a node of a rooted forest (parent
pointer) and chooses one of three forms for its payload in the slimmed
library:

* ``history``      -- metadata (revision, parent, kind, digest) stays, the
                      payload is dropped; the revision is not resumable.
* ``original``     -- the original full/delta artifact bytes are retained and
                      read exactly as before.
* ``materialized`` -- the revision is rebuilt from its source chain and stored
                      as a full snapshot; this becomes a short recovery anchor.

A recovery of target ``t`` walks parent links and reads one payload artifact
per visited revision until the first full-like anchor (an original ``full``
or a ``materialized`` node).  The read budget caps those actual artifact
reads for every protected version (explicitly required versions plus every
branch head).  Every delta artifact that remains in the slim library must
still reconstruct within the original delta-depth limit.

Cost is the sum of the *distinct* retained payload byte strings: identical
payloads shared by several revisions are stored/counted once.

For at most twelve revisions the optimizer enumerates every legal form
assignment, so the reported byte total is the global minimum over all legal
representations.
"""

from dataclasses import dataclass, replace
from hashlib import sha256
from itertools import product
from pathlib import Path
import sqlite3
from contextlib import closing

from .json_codec import encode
from .lineage_read import InvalidLineage, restore_snapshot


HISTORY = 'history'
ORIGINAL = 'original'
MATERIALIZED = 'materialized'

FORMS = (HISTORY, ORIGINAL, MATERIALIZED)

EXACT_LIMIT = 12


class SlimmingError(ValueError):
    """Base class for slimming configuration and publication failures."""


class RevisionNotResumable(InvalidLineage):
    """A slimmed revision keeps history only and cannot be resumed."""

    def __init__(self, revision, reason='payload_dropped_by_slim', *, missing=None, branch=None):
        self.revision = revision
        self.reason = reason
        self.missing = missing
        self.branch = branch
        where = f' (missing payload at revision {missing})' if missing is not None else ''
        branch = f' on branch {branch!r}' if branch else ''
        super().__init__(f'revision {revision} is not resumable after slimming{branch}: {reason}{where}')


# Convenience aliases for callers that prefer domain-neutral names.
NotResumable = RevisionNotResumable
PayloadMissing = RevisionNotResumable


class SlimmingConflict(SlimmingError):
    """The source library changed while a slimming plan was being published."""


class ReadBudgetExceeded(SlimmingError):
    """A recovery would read more payload artifacts than the configured cap."""


@dataclass(frozen=True)
class RevisionNode:
    rev: int
    parent: int | None
    batch: int
    kind: str                      # kind in the source library: 'full' | 'delta'
    digest: str                    # digest of the reconstructed snapshot
    payload: bytes                 # source artifact bytes (empty when already history-only)
    full_payload: bytes            # canonical full snapshot bytes at this revision
    has_payload: bool = True       # False for history-only rows of an already-slimmed source

    @property
    def is_original_full(self):
        return self.kind == 'full'


@dataclass(frozen=True)
class PayloadPortion:
    sha256: str
    size: int
    revisions: tuple[int, ...]

    def to_dict(self):
        return {'sha256': self.sha256, 'bytes': self.size, 'revisions': list(self.revisions)}


@dataclass
class SlimPlan:
    max_reads: int
    required: tuple[int, ...]
    protected: tuple[int, ...]
    forms: dict[int, str]
    read_counts: dict[int, int]
    delta_depths: dict[int, int]
    payload_bytes: int
    per_revision_bytes: int
    portions: tuple[PayloadPortion, ...]
    depth_limit: int = 8
    source_path: str | None = None
    optimal: bool = True
    reasons: tuple[str, ...] = ()

    @property
    def retained(self):
        return tuple(rev for rev in sorted(self.forms) if self.forms[rev] != HISTORY)

    # Naming aliases for callers that use retention vocabulary.
    @property
    def kept(self):
        return self.retained

    @property
    def dropped(self):
        return self.history_only

    @property
    def read_limit(self):
        return self.max_reads

    @property
    def total_bytes(self):
        return self.payload_bytes

    @property
    def bytes(self):
        return self.payload_bytes

    @property
    def history_only(self):
        return tuple(rev for rev in sorted(self.forms) if self.forms[rev] == HISTORY)

    @property
    def materialized(self):
        return tuple(rev for rev in sorted(self.forms) if self.forms[rev] == MATERIALIZED)

    @property
    def shared_saved_bytes(self):
        return self.per_revision_bytes - self.payload_bytes

    def form_of(self, rev):
        return self.forms.get(rev, HISTORY)

    def is_resumable(self, rev):
        return self.forms.get(rev, HISTORY) != HISTORY

    def to_dict(self):
        return {
            'max_reads': self.max_reads,
            'depth_limit': self.depth_limit,
            'source_path': self.source_path,
            'required': list(self.required),
            'protected': list(self.protected),
            'optimal': self.optimal,
            'payload_bytes': self.payload_bytes,
            'per_revision_bytes': self.per_revision_bytes,
            'shared_payload_bytes': self.shared_saved_bytes,
            'retained': list(self.retained),
            'history_only': list(self.history_only),
            'materialized': list(self.materialized),
            'forms': {str(rev): form for rev, form in sorted(self.forms.items())},
            'read_counts': {str(rev): count for rev, count in sorted(self.read_counts.items())},
            'delta_depths': {str(rev): depth for rev, depth in sorted(self.delta_depths.items())},
            'portions': [portion.to_dict() for portion in self.portions],
            'reasons': list(self.reasons),
        }


@dataclass
class LibraryGraph:
    nodes: dict[int, RevisionNode]
    branches: tuple[tuple[str, int], ...]
    depth_limit: int = 8
    source_path: str | None = None

    def node(self, rev):
        try:
            return self.nodes[rev]
        except KeyError as exc:
            raise InvalidLineage(f'unknown checkpoint revision {rev}') from exc

    def chain(self, rev):
        """Return nodes from ``rev`` up the parent chain (target first)."""
        chain = []
        current = rev
        seen = set()
        while current is not None:
            if current in seen:
                raise InvalidLineage(f'cycle in checkpoint ancestry at {current}')
            seen.add(current)
            chain.append(self.node(current))
            current = chain[-1].parent
        return chain

    def branch_head(self, name):
        for branch_name, head in self.branches:
            if branch_name == name:
                return head
        raise ValueError(f'unknown checkpoint branch {name!r}')


def check_max_reads(value):
    if type(value) is not int or isinstance(value, bool) or value < 1:
        raise ValueError('max_reads must be a positive integer (payload portions per recovery)')
    return value


def resolve_required(graph, required):
    """Return ``(explicit_versions, protected_versions)``.

    Branch heads are always added to the protected set.
    """
    if required is None:
        items = ()
    elif isinstance(required, (int, str)) and not isinstance(required, bool):
        items = (required,)
    else:
        try:
            items = tuple(required)
        except TypeError as exc:
            raise ValueError('required must be an iterable of revision ids and/or branch names') from exc

    explicit = set()
    protected = set()
    branch_heads = dict(graph.branches)
    for item in items:
        if type(item) is int and not isinstance(item, bool):
            if item not in graph.nodes:
                raise ValueError(f'required revision {item} does not exist in the library')
            explicit.add(item)
            protected.add(item)
        elif isinstance(item, str):
            if item not in branch_heads:
                raise ValueError(f'required branch {item!r} does not exist')
            explicit.add(branch_heads[item])
            protected.add(branch_heads[item])
        else:
            raise ValueError('required versions must be positive revision integers or branch names')
    for _name, head in graph.branches:
        protected.add(head)
    return tuple(sorted(explicit)), tuple(sorted(protected))


def normalize_required(graph, required):
    return resolve_required(graph, required)[1]


def load_library_graph(source, *, depth_limit=None):
    """Load a ``LineageStore``, store path or ``LibraryGraph`` into a graph.

    Every revision is reconstructed once from the source so that corruption
    is detected before a slimming result is published and the materialized
    full-payload sizes are known exactly.
    """
    if isinstance(source, LibraryGraph):
        return source
    path = getattr(source, 'path', source)
    configured_depth = getattr(source, 'max_delta_depth', 8)
    limit = configured_depth if depth_limit is None else depth_limit
    if type(limit) is not int or limit < 0:
        raise ValueError('depth_limit must be a nonnegative integer')
    path = Path(path)
    if not path.exists():
        raise FileNotFoundError(f'lineage database does not exist: {path}')

    # Explicit read transaction so every query (and every chain rebuild)
    # observes one consistent snapshot even while writers commit.
    with closing(sqlite3.connect(path, isolation_level=None)) as db:
        db.execute('PRAGMA foreign_keys=ON')
        db.execute('BEGIN')
        try:
            slimmed = bool(db.execute(
                "SELECT 1 FROM sqlite_master WHERE type='table' AND name='slim_revision'"
            ).fetchone())
            rows = db.execute(
                'SELECT revision, parent, batch, kind, digest, payload '
                'FROM training_revision ORDER BY revision').fetchall()
            branches = tuple(db.execute(
                'SELECT name, revision FROM training_branch ORDER BY name').fetchall())
            nodes = {}
            for rev, parent, batch, kind, digest, payload in rows:
                if kind not in ('full', 'delta'):
                    raise InvalidLineage(f'revision {rev} has invalid kind {kind!r}')
                if type(payload) is not bytes:
                    raise InvalidLineage(f'revision {rev} payload is missing')
                has_payload = len(payload) > 0
                # An already-slimmed source may carry empty payloads for
                # history-only revisions; those can never be rebuilt again.
                nodes[rev] = RevisionNode(rev, parent, batch, kind, digest,
                                          bytes(payload) if has_payload else b'', b'',
                                          has_payload=has_payload)
            for rev, node in nodes.items():
                if not node.has_payload:
                    continue
                # Reconstruction verifies wrappers, digests and ancestry.  On a
                # slimmed source the retained chains already end at a full-like
                # row (original full or a materialized anchor).
                document, _depth = restore_snapshot(db, rev)
                nodes[rev] = replace(nodes[rev], full_payload=encode(document))
            db.execute('COMMIT')
        except BaseException:
            db.execute('ROLLBACK')
            raise

    return LibraryGraph(nodes=nodes, branches=branches, depth_limit=limit, source_path=str(path))


class _Unrecoverable(Exception):
    def __init__(self, target, missing=None, reason='missing_full_anchor'):
        self.target = target
        self.missing = missing
        self.reason = reason


def recovery_path(graph, target, forms):
    """Simulate one recovery under a form assignment.

    Returns ``(reads, delta_count, anchor_rev, read_revisions)`` where
    ``reads`` is the number of payload artifacts actually read.
    """
    read_revs = []
    delta_count = 0
    for node in graph.chain(target):
        form = forms.get(node.rev, HISTORY)
        if form == HISTORY:
            raise _Unrecoverable(target, missing=node.rev, reason='payload_dropped_by_slim')
        read_revs.append(node.rev)
        if form == MATERIALIZED:
            return len(read_revs), delta_count, node.rev, tuple(read_revs)
        if node.kind == 'full':
            return len(read_revs), delta_count, node.rev, tuple(read_revs)
        # Original delta artifact: its bytes are applied to the base.
        delta_count += 1
    raise _Unrecoverable(target, reason='chain_has_no_full_anchor')


def payload_bytes_for(graph, forms):
    """Return ``(distinct_bytes, per_revision_bytes, portions)``."""
    contents = {}
    per_revision = 0
    for rev in sorted(graph.nodes):
        form = forms.get(rev, HISTORY)
        if form == HISTORY:
            continue
        node = graph.nodes[rev]
        payload = node.payload if form == ORIGINAL else node.full_payload
        per_revision += len(payload)
        contents.setdefault(payload, []).append(rev)
    portions = []
    total = 0
    for payload, revisions in contents.items():
        digest = sha256(payload).hexdigest()
        total += len(payload)
        portions.append(PayloadPortion(digest, len(payload), tuple(sorted(revisions))))
    portions.sort(key=lambda portion: (-portion.size, portion.sha256, portion.revisions))
    return total, per_revision, tuple(portions)


def evaluate_assignment(graph, forms, max_reads, protected):
    """Validate one assignment; return a :class:`SlimPlan`-shaped evaluation."""
    reasons = []
    read_counts = {}
    delta_depths = {}

    for target in protected:
        try:
            reads, _deltas, _anchor, _chain = recovery_path(graph, target, forms)
        except _Unrecoverable as exc:
            reasons.append(
                f'protected revision {target} cannot recover: {exc.reason}'
                + (f' at {exc.missing}' if exc.missing is not None else ''))
            continue
        read_counts[target] = reads
        if reads > max_reads:
            reasons.append(f'protected revision {target} reads {reads} payloads > limit {max_reads}')

    for node in graph.nodes.values():
        if node.kind != 'delta' or forms.get(node.rev, HISTORY) != ORIGINAL:
            continue
        try:
            _reads, delta_count, _anchor, _chain = recovery_path(graph, node.rev, forms)
        except _Unrecoverable as exc:
            reasons.append(
                f'delta revision {node.rev} cannot be rebuilt from retained ancestors: {exc.reason}'
                + (f' at {exc.missing}' if exc.missing is not None else ''))
            continue
        delta_depths[node.rev] = delta_count
        if delta_count > graph.depth_limit:
            reasons.append(
                f'delta revision {node.rev} needs {delta_count} delta steps > original depth '
                f'limit {graph.depth_limit}')

    total, per_revision, portions = payload_bytes_for(graph, forms)
    return {
        'ok': not reasons,
        'reasons': tuple(reasons),
        'payload_bytes': total,
        'per_revision_bytes': per_revision,
        'portions': portions,
        'read_counts': read_counts,
        'delta_depths': delta_depths,
    }


def _option_sets(graph):
    options = {}
    for rev, node in graph.nodes.items():
        if not node.has_payload:
            # History-only rows of an already-slimmed source cannot regain bytes.
            options[rev] = (HISTORY,)
        elif node.is_original_full:
            options[rev] = (HISTORY, ORIGINAL)
        else:
            options[rev] = (HISTORY, ORIGINAL, MATERIALIZED)
    return options


def _tie_score(forms):
    retained = sum(1 for form in forms.values() if form != HISTORY)
    materialized = sum(1 for form in forms.values() if form == MATERIALIZED)
    return (retained, materialized)


def plan_slimming(graph, *, max_reads, required=(), depth_limit=None):
    """Compute the optimal legal slim representation.

    For ``len(graph.nodes) <= 12`` every form assignment is enumerated and
    the minimum dedup payload byte total is returned.  Larger libraries use
    a deterministic greedy construction (still fully legal).
    """
    budget = check_max_reads(max_reads)
    if depth_limit is not None:
        if type(depth_limit) is not int or depth_limit < 0:
            raise ValueError('depth_limit must be a nonnegative integer')
        graph = replace(graph, depth_limit=depth_limit)
    explicit, protected = resolve_required(graph, required)

    for rev in protected:
        if not graph.nodes[rev].has_payload:
            raise RevisionNotResumable(
                rev, reason='payload_already_dropped_by_previous_slim')

    if len(graph.nodes) <= EXACT_LIMIT:
        return _exact_plan(graph, budget, explicit, protected)
    return _greedy_plan(graph, budget, explicit, protected)


def _make_plan(graph, budget, explicit, protected, forms, evaluation, *, optimal):
    complete_forms = {rev: forms.get(rev, HISTORY) for rev in sorted(graph.nodes)}
    return SlimPlan(
        max_reads=budget,
        required=tuple(explicit),
        protected=protected,
        forms=complete_forms,
        read_counts=dict(evaluation['read_counts']),
        delta_depths=dict(evaluation['delta_depths']),
        payload_bytes=evaluation['payload_bytes'],
        per_revision_bytes=evaluation['per_revision_bytes'],
        portions=evaluation['portions'],
        depth_limit=graph.depth_limit,
        source_path=graph.source_path,
        optimal=optimal,
        reasons=evaluation['reasons'],
    )


def _exact_plan(graph, budget, explicit, protected):
    revs = tuple(sorted(graph.nodes))
    options = _option_sets(graph)
    best = None
    best_eval = None

    # A always-feasible seed: materialize every protected revision itself.
    seed_forms = {rev: (ORIGINAL if graph.nodes[rev].is_original_full else MATERIALIZED)
                  for rev in protected}
    seed_eval = evaluate_assignment(graph, seed_forms, budget, protected)
    if seed_eval['ok']:
        best = (seed_eval['payload_bytes'], _tie_score(seed_forms), seed_forms)
        best_eval = seed_eval

    for choice in product(*(options[rev] for rev in revs)):
        forms = dict(zip(revs, choice, strict=True))
        evaluation = evaluate_assignment(graph, forms, budget, protected)
        if not evaluation['ok']:
            continue
        score = (evaluation['payload_bytes'], _tie_score(forms))
        if best is None or score < best[:2]:
            best = (score[0], score[1], forms)
            best_eval = evaluation

    if best is None or best_eval is None:
        # The seed above is always legal for budget >= 1, so this is defensive.
        raise SlimmingError('no legal slimming representation exists')

    return _make_plan(graph, budget, explicit, protected, best[2], best_eval, optimal=True)


def _greedy_plan(graph, budget, explicit, protected):
    forms = {rev: HISTORY for rev in graph.nodes}

    def current_path_ok(target):
        try:
            reads, _d, _a, _chain = recovery_path(graph, target, forms)
            return reads <= budget
        except _Unrecoverable:
            return False

    ordered = sorted(protected, key=lambda rev: len(graph.chain(rev)), reverse=True)
    for target in ordered:
        if current_path_ok(target):
            continue
        chain = graph.chain(target)  # target first
        best_candidate = None
        for index, node in enumerate(chain):
            reads = index + 1
            if reads > budget:
                break
            # Nodes already dropped by a previous slim cannot serve as anchor
            # or as retained segment artifacts.
            if not node.has_payload or any(not ancestor.has_payload
                                           for ancestor in chain[:index]):
                continue
            anchor_form = ORIGINAL if node.is_original_full else MATERIALIZED
            segment = [(n.rev, ORIGINAL) for n in chain[:index]]
            candidate_forms = dict(forms)
            for rev, form in segment:
                candidate_forms[rev] = form
            candidate_forms[node.rev] = anchor_form
            evaluation = evaluate_assignment(graph, candidate_forms, budget, protected)
            if not evaluation['ok']:
                continue
            marginal = evaluation['payload_bytes']
            key = (marginal, _tie_score(candidate_forms))
            if best_candidate is None or key < best_candidate[0]:
                best_candidate = (key, candidate_forms, evaluation)
        if best_candidate is None:
            # Fall back to self-materialization, always within one read.
            forms[target] = ORIGINAL if graph.nodes[target].is_original_full else MATERIALIZED
            continue
        forms = best_candidate[1]

    # Cleanup: drop any retained form that is not needed for legality.
    for rev in sorted(graph.nodes, reverse=True):
        if forms[rev] == HISTORY:
            continue
        trial = dict(forms)
        trial[rev] = HISTORY
        evaluation = evaluate_assignment(graph, trial, budget, protected)
        if evaluation['ok']:
            forms = trial

    evaluation = evaluate_assignment(graph, forms, budget, protected)
    if not evaluation['ok']:
        raise SlimmingError('greedy slimming failed to construct a legal representation')
    return _make_plan(graph, budget, explicit, protected, forms, evaluation, optimal=False)
