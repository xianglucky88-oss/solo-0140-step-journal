from .accumulator import Accumulator
from .training_state import TrainingState
from .wire_fields import integer, vector


def decode_state(data, dimension, config):
    weights = vector(data, 'weights', dimension)
    velocity = vector(data, 'velocity', dimension)
    batches, updates = integer(data, 'batches'), integer(data, 'updates')
    pending = data['pending']
    count, examples = integer(pending, 'batches'), integer(pending, 'examples')
    derivative = vector(pending, 'gradient', dimension)
    if divmod(batches, config.accumulation) != (updates, count):
        raise ValueError('optimizer and pending batch counts disagree')
    if not count <= examples <= count * config.batch_size or (not count and any(derivative)):
        raise ValueError('invalid pending gradient count')
    return TrainingState(weights, velocity, Accumulator(derivative, count, examples), updates, batches)
