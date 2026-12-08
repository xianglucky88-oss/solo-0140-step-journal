from math import isfinite
from .wire_fields import integer
from .work_order import TOTAL_WEIGHT
from .weighted_state import CommitRecord, ConditionAccumulator, WeightedState


def _vector(value, dimension):
    if not isinstance(value, (list, tuple)) or len(value) != dimension \
            or any(type(x) not in (float, int) or not isfinite(x) for x in value):
        raise ValueError('invalid vector')
    return tuple(float(x) for x in value)


def _matrix(value, rows, dimension):
    if not isinstance(value, (list, tuple)) or len(value) != rows:
        raise ValueError('invalid gradient matrix')
    return tuple(_vector(row, dimension) for row in value)


def _counts(value, conditions):
    if not isinstance(value, (list, tuple)) or len(value) != conditions \
            or any(type(x) is not int or x < 0 for x in value):
        raise ValueError('invalid condition counts')
    return tuple(value)


def _allocation(value, order):
    if not isinstance(value, (list, tuple)) or len(value) != len(order.conditions) \
            or any(type(x) is not int for x in value):
        raise ValueError('invalid allocation')
    if sum(value) != TOTAL_WEIGHT or any(
            not lower <= x <= upper for x, lower, upper in zip(value, order.lower, order.upper, strict=True)):
        raise ValueError('allocation violates the work order')
    return tuple(value)


def _risks(value, conditions, counts):
    if not isinstance(value, (list, tuple)) or len(value) != conditions:
        raise ValueError('invalid risk record')
    risks = []
    for risk, count in zip(value, counts, strict=True):
        if risk is None:
            if count:
                raise ValueError('present condition is missing a risk')
            risks.append(None)
        else:
            if not count or type(risk) not in (float, int) or not isfinite(risk) or risk < 0:
                raise ValueError('invalid condition risk')
            risks.append(float(risk))
    return tuple(risks)


def decode_state(data, dimension, config, order):
    conditions = len(order.conditions)
    weights = _vector(data['weights'], dimension)
    velocity = _vector(data['velocity'], dimension)
    batches, updates = integer(data, 'batches'), integer(data, 'updates')
    allocation = _allocation(data['allocation'], order)
    pending = data['pending']
    count = integer(pending, 'batches')
    gradient = _matrix(pending['gradient'], conditions, dimension)
    squares = _vector(pending['squares'], conditions)
    counts = _counts(pending['counts'], conditions)
    if any(square < 0 for square in squares):
        raise ValueError('invalid pending squares')
    if divmod(batches, config.accumulation) != (updates, count):
        raise ValueError('optimizer and pending batch counts disagree')
    examples = sum(counts)
    if not count <= examples <= count * config.batch_size \
            or (not count and (any(counts) or any(squares) or any(any(group) for group in gradient))):
        raise ValueError('invalid pending gradient count')
    return WeightedState(weights, velocity, ConditionAccumulator(gradient, squares, counts, count),
                         allocation, updates, batches)


def decode_commits(data, config, order, dimension):
    if not isinstance(data, (list, tuple)) or any(not isinstance(entry, dict) for entry in data):
        raise ValueError('invalid commit journal')
    conditions = len(order.conditions)
    commits = []
    previous = tuple(order.initial)
    for entry in data:
        update = integer(entry, 'update', minimum=1)
        batches = integer(entry, 'batches', minimum=1)
        if update != len(commits) + 1 or batches != update * config.accumulation:
            raise ValueError('commit journal is not sequential')
        counts = _counts(entry['counts'], conditions)
        if not config.accumulation <= sum(counts) <= config.accumulation * config.batch_size:
            raise ValueError('invalid commit counts')
        risks = _risks(entry['risks'], conditions, counts)
        allocation = _allocation(entry['allocation'], order)
        transferred = integer(entry, 'transferred')
        if transferred > order.budget or transferred != sum(
                max(0, before - after) for before, after in zip(previous, allocation, strict=True)):
            raise ValueError('invalid commit transfer')
        if any(risks[index] is None and allocation[index] != previous[index] for index in range(conditions)):
            raise ValueError('absent condition weight changed')
        gradient = _vector(entry['gradient'], dimension)
        weights = _vector(entry['weights'], dimension)
        velocity = _vector(entry['velocity'], dimension)
        commits.append(CommitRecord(update, batches, counts, risks, allocation, transferred,
                                    gradient, weights, velocity))
        previous = allocation
    return tuple(commits)
