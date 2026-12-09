"""Checkpoint field codecs for sparse mode.

The sparse state stores only present coordinates:

* ``weights``: ``[[coordinate, value], ...]`` sorted by coordinate
* ``intercept``: a float (never shrunk)
* ``velocity`` is omitted entirely (sparse mode has no momentum)
* ``pending.gradient``: the same coordinate-pair layout, intercept under ``-1``

The declared dimension lives in ``state.dimension`` and is independent of the
stored coordinate count, which keeps checkpoint size proportional to the
features that actually appeared rather than the declared width.
"""

from math import isfinite

from .sparse_accumulator import SparseAccumulator
from .sparse_data import SparseWeights
from .sparse_state import SparseState
from .wire_fields import integer


def _finite(record, key):
    value = record[key]
    if type(value) not in (float, int) or not isfinite(value):
        raise ValueError(f'invalid float: {key}')
    return float(value)


def sparse_pairs(record, key, dimension, allow_intercept=False):
    value = record[key]
    if not isinstance(value, (list, tuple)):
        raise ValueError(f'invalid sparse vector: {key}')
    seen = set()
    pairs = []
    for entry in value:
        if not isinstance(entry, (list, tuple)) or len(entry) != 2:
            raise ValueError(f'invalid sparse pair: {key}')
        index, item = entry
        if type(index) is not int or index < -1 or (dimension is not None and index >= dimension):
            raise ValueError(f'invalid sparse coordinate: {key}')
        if index == -1 and not allow_intercept:
            raise ValueError(f'intercept coordinate not allowed: {key}')
        if index in seen:
            raise ValueError(f'duplicate sparse coordinate: {key}')
        if type(item) not in (float, int) or not isfinite(item):
            raise ValueError(f'invalid sparse value: {key}')
        if item == 0:
            raise ValueError(f'sparse vector must omit zero values: {key}')
        seen.add(index)
        pairs.append((index, float(item)))
    if pairs != sorted(pairs):
        raise ValueError(f'sparse vector must be sorted: {key}')
    return pairs


def encode_sparse_weights(weights):
    return [[index, value] for index, value in weights.items()]


def encode_sparse_state(state, dimension):
    return {'dimension': dimension,
            'weights': encode_sparse_weights(state.weights),
            'intercept': state.weights.intercept,
            'pending': {'gradient': [[index, value] for index, value in state.pending.gradient.items()
                                    if index != -1],
                        'intercept': state.pending.gradient.get(-1, 0.0),
                        'batches': state.pending.batches, 'examples': state.pending.examples},
            'updates': state.updates, 'batches': state.batches}


def decode_sparse_state(data, dimension, config):
    recorded = integer(data, 'dimension')
    if recorded != dimension:
        raise ValueError('checkpoint declared dimension differs')
    weights = sparse_pairs(data, 'weights', dimension)
    intercept = _finite(data, 'intercept')
    updates, batches = integer(data, 'updates'), integer(data, 'batches')
    pending = data['pending']
    count, examples = integer(pending, 'batches'), integer(pending, 'examples')
    derivative = dict(sparse_pairs(pending, 'gradient', dimension))
    pending_intercept = _finite(pending, 'intercept')
    if pending_intercept != 0.0:
        derivative[-1] = pending_intercept
    if divmod(batches, config.accumulation) != (updates, count):
        raise ValueError('optimizer and pending batch counts disagree')
    if not count <= examples <= count * config.batch_size or (not count and derivative):
        raise ValueError('invalid pending gradient count')
    return SparseState(SparseWeights(weights, intercept, dimension),
                       SparseAccumulator(derivative, count, examples), updates, batches)
