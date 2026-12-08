from .accumulator import Accumulator
from .subjects import SubjectGradient
from .training_state import TrainingState
from .wire_fields import integer, vector


def decode_state(data, dimension, config, *, private=False):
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
    subjects = decode_subjects(data, dimension, count, private)
    return TrainingState(weights, velocity, Accumulator(derivative, count, examples), updates, batches, subjects)


def decode_subjects(data, dimension, pending_batches, private):
    if 'subjects' not in data:
        if pending_batches:
            raise ValueError('subject totals must track the open window')
        return ()
    raw = data['subjects']
    if not isinstance(raw, (list, tuple)):
        raise ValueError('invalid subject totals')
    subjects = []
    seen = set()
    for item in raw:
        if not isinstance(item, dict) or set(item) != {'subject', 'gradient'}:
            raise ValueError('invalid subject total fields')
        name = item['subject']
        if not isinstance(name, str) or not name or name in seen:
            raise ValueError('invalid subject identifier')
        seen.add(name)
        subjects.append(SubjectGradient(name, vector(item, 'gradient', dimension)))
    if private:
        if bool(subjects) != bool(pending_batches):
            raise ValueError('subject totals must track the open window')
    elif subjects:
        raise ValueError('non-private checkpoint must not carry subject totals')
    return tuple(subjects)
