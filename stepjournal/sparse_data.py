"""Sparse sample, dataset, vector, and weight primitives.

These types let a declared (possibly enormous) feature dimension stay implicit:
samples store only present coordinates, and weights store only nonzero ones.
Missing coordinates always read as ``0.0`` exactly as in the dense reference.
"""

from collections.abc import Mapping
from dataclasses import dataclass
from math import isfinite
from numbers import Number


def _is_number(value):
    return isinstance(value, Number) and not isinstance(value, bool)


def _pairs(entries):
    """Normalize feature entries to a sorted tuple of unique ``(index, value)`` pairs.

    Accepts a mapping, an iterable of ``(index, value)`` pairs, or a dense
    sequence of numbers (indices become ``0..n-1``).  Missing coordinates are
    omitted, which is what keeps wide declared dimensions cheap.
    """
    if isinstance(entries, Mapping):
        items = entries.items()
    elif isinstance(entries, (list, tuple)) and entries and all(_is_number(x) for x in entries):
        items = enumerate(entries)
    else:
        items = entries
    combined = {}
    for entry in items:
        if not isinstance(entry, (tuple, list)) or len(entry) != 2:
            raise ValueError('sparse feature entries must be (index, value) pairs')
        index, value = entry
        if type(index) is not int or index < 0:
            raise ValueError('sparse feature index must be a nonnegative integer')
        if not _is_number(value):
            raise ValueError('sparse feature value must be a number')
        value = float(value)
        if not isfinite(value):
            raise ValueError('training data must be finite')
        combined[index] = combined.get(index, 0.0) + value
    return tuple(sorted((index, value) for index, value in combined.items() if value != 0.0))


def feature_entries(features):
    """Read sparse entries from any supported feature representation."""
    if isinstance(features, (SparseVector,)):
        return tuple(features.items())
    if isinstance(features, SparseSample):
        return features.features
    if isinstance(features, Mapping):
        return _pairs(features)
    if isinstance(features, (list, tuple)) and features and all(
            isinstance(x, (tuple, list)) and len(x) == 2 and type(x[0]) is int for x in features):
        return _pairs(features)
    if isinstance(features, (list, tuple)):
        # Dense leftover positions are zero by definition.
        return _pairs(features)
    raise ValueError('cannot read sparse features')


@dataclass(frozen=True, init=False)
class SparseSample:
    """A sample whose missing coordinates are implicitly zero.

    ``features`` may be a mapping, an iterable of ``(coordinate, value)`` pairs,
    or a dense sequence.  It is normalized to a sorted tuple, so the declared
    dimension is never materialized.
    """

    features: tuple[tuple[int, float], ...]
    target: float

    def __init__(self, features, target):
        object.__setattr__(self, 'features', feature_entries(features))
        if not _is_number(target):
            raise ValueError('sparse target must be a number')
        target = float(target)
        if not isfinite(target):
            raise ValueError('training data must be finite')
        object.__setattr__(self, 'target', target)

    @property
    def entries(self):
        return self.features

    def items(self):
        return iter(self.features)

    def get(self, index, default=0.0):
        for coordinate, value in self.features:
            if coordinate == index:
                return value
        return default

    def to_dense(self, dimension):
        values = [0.0] * dimension
        for index, value in self.features:
            if index >= dimension:
                raise ValueError('sparse coordinate exceeds the declared dimension')
            values[index] = value
        return tuple(values)

    def __len__(self):
        return len(self.features)


def sample_entries(sample):
    """Return zero-omitting ``(coordinate, value)`` entries for a sample."""
    if isinstance(sample, SparseSample):
        return sample.features
    if isinstance(sample, (tuple, list)) and len(sample) == 2 and not _is_number(sample[0]):
        # A ``(features, target)`` pair.
        return feature_entries(sample[0])
    return feature_entries(getattr(sample, 'features', sample))


def sample_target(sample):
    if hasattr(sample, 'target'):
        value = sample.target
    elif isinstance(sample, (tuple, list)) and len(sample) == 2:
        value = sample[1]
    else:
        raise ValueError('sample does not expose a target')
    if not _is_number(value):
        raise ValueError('sample target must be a number')
    value = float(value)
    if not isfinite(value):
        raise ValueError('sample target must be finite')
    return value


def feature_target(sample):
    """Return ``(entries, target)`` for a sample or ``(features, target)`` pair."""
    if isinstance(sample, (tuple, list)) and len(sample) == 2 and not _is_number(sample[0]):
        return feature_entries(sample[0]), sample_target(sample)
    return sample_entries(sample), sample_target(sample)


def row_entries(samples):
    """Return zero-omitting ``(entries, target)`` pairs for an iterable of samples."""
    return [feature_target(sample) for sample in samples]


@dataclass(frozen=True, init=False)
class SparseDataset:
    """Samples over a declared feature dimension only a few of which appear."""

    samples: tuple
    dimension: int

    def __init__(self, samples=None, dimension=None, *, width=None, declared_dimension=None, rows=None,
                 feature_dimension=None):
        if samples is None:
            samples = rows
        if dimension is None:
            dimension = width if width is not None else declared_dimension
            if dimension is None:
                dimension = feature_dimension
        if samples is None:
            raise ValueError('sparse dataset requires samples')
        converted = []
        for row in tuple(samples):
            if isinstance(row, SparseSample):
                converted.append(row)
            elif isinstance(row, (tuple, list)) and len(row) == 2:
                converted.append(SparseSample(row[0], row[1]))
            else:
                raise ValueError('sparse dataset requires SparseSample rows')
        rows = tuple(converted)
        if not rows:
            raise ValueError('sparse dataset requires at least one sample')
        if dimension is None:
            dimension = max((index for row in rows for index, _ in row.features), default=-1) + 1
        if type(dimension) is not int or dimension < 1:
            raise ValueError('declared dimension must be a positive integer')
        for row in rows:
            if any(index >= dimension for index, _ in row.features):
                raise ValueError('sparse feature index exceeds the declared dimension')
        object.__setattr__(self, 'samples', rows)
        object.__setattr__(self, 'dimension', dimension)

    @property
    def width(self):
        """The declared feature dimension; no dense storage is implied."""
        return self.dimension

    @property
    def declared_dimension(self):
        return self.dimension

    @property
    def sparse(self):
        return True

    def __len__(self):
        return len(self.samples)


def is_sparse_dataset(dataset):
    return isinstance(dataset, SparseDataset) or getattr(dataset, 'sparse', False) is True


class SparseVector:
    """An immutable coordinate vector that stores only nonzero values.

    Reading a missing coordinate returns ``0.0`` exactly like a dense vector,
    while iteration and length only expose the coordinates actually stored.
    """

    __slots__ = ('_values',)

    def __init__(self, values=()):
        source = values.items() if isinstance(values, Mapping) else values
        stored = {}
        for index, value in source:
            if type(index) is not int or index < 0:
                raise ValueError('sparse coordinate must be a nonnegative integer')
            if not _is_number(value):
                raise ValueError('sparse values must be numeric')
            value = float(value)
            if not isfinite(value):
                raise ValueError('sparse values must be finite')
            if value != 0.0:
                stored[index] = value
        self._values = {index: stored[index] for index in sorted(stored)}

    def __getitem__(self, index):
        if type(index) is not int:
            raise TypeError('sparse coordinate must be an integer')
        return self._values.get(index, 0.0)

    def __contains__(self, index):
        return index in self._values

    def __iter__(self):
        return iter(self._values)

    def __len__(self):
        return len(self._values)

    def keys(self):
        return self._values.keys()

    def items(self):
        return self._values.items()

    def values(self):
        return self._values.values()

    def get(self, index, default=0.0):
        return self._values.get(index, default)

    def to_dense(self, dimension=None):
        if dimension is None:
            dimension = max(self._values, default=-1) + 1
        values = [0.0] * dimension
        for index, value in self._values.items():
            if index >= dimension:
                raise ValueError('sparse coordinate exceeds the requested dimension')
            values[index] = value
        return tuple(values)

    def __eq__(self, other):
        if isinstance(other, SparseVector):
            return self._values == other._values
        if isinstance(other, Mapping):
            try:
                normalized = {index: float(value) for index, value in other.items() if float(value) != 0.0}
            except (TypeError, ValueError):
                return NotImplemented
            return self._values == normalized
        return NotImplemented

    def __hash__(self):
        return hash(frozenset(self._values.items()))

    def __repr__(self):
        return f'SparseVector({self._values!r})'


class SparseWeights(Mapping):
    """A sparse map of feature coordinate to nonzero weight.

    Indexing follows the dense convention for present coordinates (missing ones
    read ``0.0``) and additionally accepts ``-1`` (or the declared dimension)
    for the intercept.  As a mapping it exposes only the nonzero feature
    weights, so ``len`` and iteration stay proportional to the features that
    actually appeared, never to the declared dimension.
    """

    __slots__ = ('_features', '_intercept', '_dimension')

    def __init__(self, features=(), intercept=None, dimension=None):
        if isinstance(features, SparseWeights):
            if intercept is None:
                intercept = features._intercept
            if dimension is None:
                dimension = features._dimension
            features = features._features
        if intercept is None:
            intercept = 0.0
        if isinstance(features, SparseVector):
            features = features.items()
        self._features = dict(SparseVector(features))
        if not _is_number(intercept):
            raise ValueError('intercept must be a number')
        self._intercept = float(intercept)
        if not isfinite(self._intercept):
            raise ValueError('intercept must be finite')
        if dimension is not None:
            if type(dimension) is not int or dimension < 1:
                raise ValueError('declared dimension must be a positive integer')
            for index in self._features:
                if index >= dimension:
                    raise ValueError('sparse coordinate exceeds the declared dimension')
        self._dimension = dimension

    @property
    def features(self):
        return SparseVector(self._features)

    @property
    def feature_map(self):
        return dict(self._features)

    @property
    def intercept(self):
        return self._intercept

    @property
    def dimension(self):
        return self._dimension

    @property
    def size(self):
        """The dense vector length a caller would need, computed without materializing."""
        if self._dimension is not None:
            return self._dimension + 1
        return max(self._features, default=-1) + 2

    def __getitem__(self, index):
        if type(index) is not int:
            raise TypeError('weight coordinate must be an integer')
        if index == -1 or (self._dimension is not None and index == self._dimension):
            return self._intercept
        if index < 0:
            return 0.0
        return self._features.get(index, 0.0)

    def __iter__(self):
        return iter(self._features)

    def __len__(self):
        return len(self._features)

    def __contains__(self, index):
        return type(index) is int and index in self._features

    def keys(self):
        return self._features.keys()

    def items(self):
        return self._features.items()

    def values(self):
        return self._features.values()

    def get(self, index, default=None):
        if index == -1 or (self._dimension is not None and index == self._dimension):
            return self._intercept
        return self._features.get(index, default)

    def to_dense(self, dimension=None):
        dimension = self._dimension if dimension is None else dimension
        if dimension is None:
            dimension = max(self._features, default=-1) + 1
        if self._dimension is not None and dimension < self._dimension:
            raise ValueError('dense view is narrower than the declared dimension')
        values = [0.0] * dimension
        for index, value in self._features.items():
            if index >= dimension:
                raise ValueError('sparse coordinate exceeds the requested dimension')
            values[index] = value
        return tuple(values) + (self._intercept,)

    def __eq__(self, other):
        if isinstance(other, SparseWeights):
            return (self._features == other._features and self._intercept == other._intercept
                    and (self._dimension is None or other._dimension is None
                         or self._dimension == other._dimension))
        return NotImplemented

    def __repr__(self):
        return f'SparseWeights({self._features!r}, intercept={self._intercept!r})'


def pad_weights(weights, dimension):
    """Attach a declared dimension to a sparse weight view."""
    if isinstance(weights, SparseWeights):
        return SparseWeights(weights.feature_map, weights.intercept, dimension)
    return SparseWeights(weights, dimension=dimension)
