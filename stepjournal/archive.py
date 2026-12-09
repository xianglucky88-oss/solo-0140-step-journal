from dataclasses import dataclass
from hashlib import sha256
from hmac import compare_digest
from pathlib import Path

from .atomic import publish
from .config import TrainingConfig
from .data import Dataset, Sample
from .identities import config_identity
from .journal import WindowRecord, decode_batch, encode_window
from .json_codec import decode, encode
from .replay import apply_cancellation, apply_replacement, initial_state, replay_original, replacement_pattern
from .update import process_batch
from .wire_fields import integer

VERSION = 1


@dataclass(frozen=True)
class CommitRecord:
    """One completed commit (closed accumulation window) captured in an archive."""

    index: int
    batches: tuple[tuple[Sample, ...], ...]

    @property
    def samples(self):
        return tuple(row for batch in self.batches for row in batch)

    @property
    def sample_count(self):
        return sum(len(batch) for batch in self.batches)


@dataclass(frozen=True)
class ReplacementResult:
    """Weights, intercept and momentum at the end of the queried replacement training."""

    commit: int
    weights: tuple[float, ...]
    intercept: float
    momentum: tuple[float, ...]
    updates: int
    batches: int
    cancelled: bool

    def document(self):
        return {'commit': self.commit, 'weights': list(self.weights), 'intercept': self.intercept,
                'momentum': list(self.momentum), 'updates': self.updates, 'batches': self.batches,
                'cancelled': self.cancelled}


class TrainingArchive:
    """A self-contained, offline-usable record of completed training commits."""

    def __init__(self, document):
        body = validate_archive(document)
        self._body = body

    # ------------------------------------------------------------------ sealing

    @classmethod
    def seal(cls, run):
        """Capture every completed commit plus the resumable partial window, without the dataset itself."""
        config, journal, width = run.config, run.journal, run.dataset.width
        if journal.active:
            if len(journal.active) != run.state.pending.batches:
                raise ValueError('training journal does not match the active accumulation window')
            replayed_pending = _pending_gradient(run.state.weights, journal.active)
            if replayed_pending != run.state.pending.gradient:
                raise ValueError('recorded active window does not reproduce the pending gradient')
        commits = [encode_window(window) for window in journal.windows]
        expected = replay_original(journal.windows, config, width)
        if (expected.weights, expected.velocity, expected.updates) != (
                run.state.weights, run.state.velocity, run.state.updates):
            raise ValueError('recorded training commits do not reproduce the model state')
        body = {
            'version': VERSION,
            'config': config.__dict__,
            'config_identity': config_identity(config),
            'width': width,
            'commits': commits,
            'active': [[*row.features, row.target] for batch in journal.active for row in batch],
            'snapshot': run.snapshot(),
            'final': {'weights': list(run.state.weights[:-1]), 'intercept': run.state.weights[-1],
                      'momentum': list(run.state.velocity), 'updates': run.state.updates,
                      'batches': run.state.batches},
        }
        return cls({'body': body, 'sha256': sha256(encode(body)).hexdigest()})

    def write(self, path):
        destination = Path(path)
        destination.parent.mkdir(parents=True, exist_ok=True)
        publish(destination, encode(self._envelope()))
        return destination

    @classmethod
    def open(cls, path):
        try:
            document = decode(Path(path).read_bytes())
        except OSError as exc:
            raise ValueError(f'cannot read training archive: {path}') from exc
        return cls(document)

    # ------------------------------------------------------------------ queries

    @property
    def config(self):
        return TrainingConfig(**self._body['config'])

    @property
    def width(self):
        return self._body['width']

    @property
    def commits(self):
        return tuple(CommitRecord(index, tuple(tuple(decode_batch(batch, self.width)) for batch in window))
                     for index, window in enumerate(self._body['commits']))

    @property
    def commit_count(self):
        return len(self._body['commits'])

    def original_result(self):
        """The final weights, intercept and momentum of the recorded training."""
        final = self._body['final']
        return ReplacementResult(self.commit_count - 1, tuple(final['weights']), final['intercept'],
                                 tuple(final['momentum']), final['updates'], final['batches'], False)

    def replace(self, commit, samples):
        """Replay the same configuration with one commit's batch replaced; this archive never changes."""
        index = integer({'commit': commit}, 'commit')
        if not 0 <= index < self.commit_count:
            raise ValueError('replacement target must be a completed commit')
        rows = _validate_samples(samples, self.width)
        config, windows = self.config, self.commits
        state = initial_state(self.width)
        for position, window in enumerate(windows):
            if position == index:
                if not rows:
                    state = apply_cancellation(state, self.width)
                else:
                    pattern = replacement_pattern(window, len(rows), config.batch_size)
                    state = apply_replacement(state, rows, pattern, config)
            else:
                for batch in window.batches:
                    state = process_batch(state, list(batch), config)
        cancelled = not rows
        return ReplacementResult(index, state.weights[:-1], state.weights[-1], state.velocity,
                                 state.updates, state.batches, cancelled)

    def resume(self):
        """Rebuild a runnable TrainingRun offline, including any unfinished window.

        The embedded snapshot carries the recorded journal, so every sample consumed so far is
        restored without the original data source. The returned run uses a same-sized proxy
        dataset to keep the stored permutation addressable; callers holding the real data can
        instead resume through ``TrainingRun.resume`` with it and continue training normally.
        """
        from .engine import TrainingRun

        return TrainingRun.resume(self._proxy_dataset(), self.config, self._body['snapshot'], offline=True)

    def _proxy_dataset(self):
        size = len(self._body['snapshot']['cursor']['indices'])
        return Dataset(tuple(Sample((0.0,) * self.width, 0.0) for _ in range(size)))

    # ------------------------------------------------------------------ internals

    def _envelope(self):
        return {'body': self._body, 'sha256': sha256(encode(self._body)).hexdigest()}

    def document(self):
        return decode(encode(self._envelope()))


def _validate_samples(samples, width):
    rows = tuple(samples)
    if any(not isinstance(row, Sample) for row in rows):
        raise ValueError('replacement samples must be Sample instances')
    for row in rows:
        if len(row.features) != width:
            raise ValueError('replacement samples must match the archived feature width')
    return rows


def _pending_gradient(weights, active_batches):
    """Reproduce the partial window's accumulated gradient at its starting weights."""
    from .accumulator import Accumulator
    from .gradient import gradient

    pending = Accumulator.empty(len(weights))
    for batch in active_batches:
        pending = pending.add(gradient(weights, list(batch)), len(batch))
    return pending.gradient


def validate_archive(document):
    try:
        body = document['body']
        checksum = document['sha256']
        if not isinstance(checksum, str) or not compare_digest(checksum, sha256(encode(body)).hexdigest()):
            raise ValueError('training archive checksum mismatch')
        if integer(body, 'version') != VERSION:
            raise ValueError('unsupported training archive version')
        width = integer(body, 'width', minimum=1)
        config = TrainingConfig(**body['config'])
        if body['config_identity'] != config_identity(config):
            raise ValueError('archived configuration identity mismatch')
        commits = body['commits']
        if not isinstance(commits, list) or not commits:
            raise ValueError('training archive requires at least one completed commit')
        windows = []
        for window in commits:
            if not isinstance(window, list) or len(window) != config.accumulation:
                raise ValueError('archived commit must contain one full accumulation window')
            windows.append(WindowRecord(tuple(decode_batch(batch, width) for batch in window)))
        snapshot = body['snapshot']
        if not isinstance(snapshot, dict) or snapshot['config'] != config_identity(config):
            raise ValueError('archived snapshot configuration disagrees')
        if len(snapshot['state']['weights']) != width + 1:
            raise ValueError('archived snapshot has the wrong model width')
        replay_state = replay_original(windows, config, width)
        final = body['final']
        if (replay_state.weights, replay_state.velocity) != (
                (*final['weights'], final['intercept']), tuple(final['momentum'])):
            raise ValueError('archived commits do not reproduce the final state')
        if not isinstance(body['active'], list):
            raise ValueError('archived active window must be a list')
        if body['active']:
            decode_batch(body['active'], width)
    except (KeyError, TypeError, OverflowError, ArithmeticError) as exc:
        raise ValueError('invalid training archive') from exc
    return body
