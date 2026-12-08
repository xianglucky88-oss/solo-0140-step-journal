from math import isfinite
from .allocation import allocate
from .weighted_state import CommitRecord, ConditionAccumulator, WeightedState


def process_batch(state, rows, conditions, config, order):
    pending = state.pending.add(state.weights, rows, conditions)
    if not all(isfinite(value) for group in pending.gradient for value in group) \
            or not all(map(isfinite, pending.squares)):
        raise ArithmeticError('nonfinite accumulated gradient')
    weights, velocity, allocation, updates, commit = state.weights, state.velocity, state.allocation, state.updates, None
    if pending.batches == config.accumulation:
        risks = tuple(squares / count if count else None
                      for squares, count in zip(pending.squares, pending.counts, strict=True))
        allocation = allocate(state.allocation, risks, order)
        present = [index for index in range(len(risks)) if pending.counts[index]]
        total = sum(allocation[index] for index in present)
        gradient = tuple(
            sum(allocation[index] * pending.gradient[index][axis] / pending.counts[index] for index in present) / total
            for axis in range(len(weights)))
        velocity = tuple(config.momentum * v + g for v, g in zip(velocity, gradient, strict=True))
        weights = tuple(w - config.learning_rate * v for w, v in zip(weights, velocity, strict=True))
        if not all(map(isfinite, (*weights, *velocity))):
            raise ArithmeticError('nonfinite optimizer state')
        updates += 1
        commit = CommitRecord(updates, state.batches + 1, pending.counts, risks, allocation,
                              sum(max(0, before - after)
                                  for before, after in zip(state.allocation, allocation, strict=True)),
                              gradient, weights, velocity)
        pending = ConditionAccumulator.empty(len(risks), len(weights))
    return WeightedState(weights, velocity, pending, allocation, updates, state.batches + 1), commit
