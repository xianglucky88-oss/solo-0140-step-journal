from dataclasses import dataclass
from math import isfinite

from .data import Sample


@dataclass(frozen=True)
class WindowRecord:
    """The ordered mini-batches consumed by one completed accumulation window."""

    batches: tuple[tuple[Sample, ...], ...]

    def __post_init__(self):
        batches = tuple(tuple(batch) for batch in self.batches)
        if not batches or any(not batch or any(not isinstance(row, Sample) for row in batch) for batch in batches):
            raise ValueError('a committed window requires nonempty sample batches')
        object.__setattr__(self, 'batches', batches)

    @property
    def samples(self):
        return tuple(row for batch in self.batches for row in batch)

    @property
    def sample_count(self):
        return sum(len(batch) for batch in self.batches)


class TrainingJournal:
    """Records the ordered samples behind every mini-batch and window close."""

    def __init__(self, windows=(), active=()):
        self.windows = list(windows)
        self.active = list(active)

    def record_batch(self, samples):
        self.active.append(tuple(samples))

    def close_window(self):
        if not self.active:
            raise ValueError('cannot close an empty accumulation window')
        self.windows.append(WindowRecord(tuple(self.active)))
        self.active = []

    @property
    def commit_count(self):
        return len(self.windows)

    def document(self):
        return {'windows': [encode_window(window) for window in self.windows],
                'active': [encode_batch(batch) for batch in self.active]}

    @classmethod
    def from_document(cls, document, width):
        try:
            windows = tuple(WindowRecord(tuple(decode_batch(batch, width) for batch in window))
                            for window in document['windows'])
            active = tuple(decode_batch(batch, width) for batch in document['active'])
        except (KeyError, TypeError, OverflowError) as exc:
            raise ValueError('invalid training journal fields') from exc
        return cls(windows, active)


def encode_batch(batch):
    return [[*row.features, row.target] for row in batch]


def encode_window(window):
    return [encode_batch(batch) for batch in window.batches]


def decode_batch(document, width):
    if not isinstance(document, list) or not document:
        raise ValueError('archived mini-batch must be a nonempty list')
    rows = []
    for entry in document:
        if not isinstance(entry, list) or len(entry) != width + 1:
            raise ValueError('archived sample has the wrong feature width')
        if any(type(value) not in (int, float) or not isfinite(value) for value in entry):
            raise ValueError('archived samples must be finite numbers')
        rows.append(Sample(tuple(entry[:-1]), entry[-1]))
    return tuple(rows)
