from math import isfinite

from .accumulator import Accumulator
from .gradient import gradient
from .optimizer import momentum_step
from .privacy import private_window_step
from .subjects import SubjectGradient
from .training_state import TrainingState


def process_private_batch(state, rows, subjects, config, privacy, noise_random):
    """Accumulate one micro-batch; at the window boundary apply the private step.

    Weights do not move inside a window, so every record gradient is evaluated at
    the window-start parameters, as required for the subject totals. Short
    micro-batches are counted by their actual number of records through the
    shared accumulator.
    """

    window_weights = state.weights
    pending = state.pending.add(gradient(window_weights, rows), len(rows))
    if not all(map(isfinite, pending.gradient)):
        raise ArithmeticError('nonfinite accumulated gradient')

    totals = {item.subject: list(item.gradient) for item in state.subjects}
    for row, subject in zip(rows, subjects, strict=True):
        values = gradient(window_weights, [row])
        if subject not in totals:
            totals[subject] = [0.0] * len(window_weights)
        for index, value in enumerate(values):
            totals[subject][index] += value
    window_subjects = tuple(SubjectGradient(subject, tuple(totals[subject])) for subject in totals)

    weights, velocity, updates = state.weights, state.velocity, state.updates
    if pending.batches < config.accumulation:
        return TrainingState(weights, velocity, pending, updates, state.batches + 1, window_subjects)

    clipped, derivative = private_window_step(window_subjects, len(weights), privacy, noise_random)
    weights, velocity = momentum_step(weights, velocity, derivative, 1, config)
    if not all(map(isfinite, (*weights, *velocity))):
        raise ArithmeticError('nonfinite optimizer state')
    return TrainingState(weights, velocity, Accumulator.empty(len(weights)), updates + 1,
                         state.batches + 1, ())
