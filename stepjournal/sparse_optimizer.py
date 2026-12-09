from math import isfinite

from .sparse_data import SparseWeights


def l1_step(weights, derivative, count, config):
    """Perform one committed update: count-normalized gradient, then L1 proximal shrink.

    ``derivative`` is the window-summed gradient (feature coordinates plus
    ``-1`` for the intercept).  Dividing it by the *actual* sample count and
    scaling by the learning rate reproduces the dense reference's square-error
    gradient step.  Then every feature weight is soft-thresholded by the same
    configured L1 strength:

        w_j <- sign(w_j) * max(|w_j| - l1, 0)

    The intercept is never shrunk.

    Feature weights that are already zero shrink to zero (a nonnegative
    threshold cannot lift them), so a coordinate that has been zeroed out is
    never resurrected by shrinkage; only a later gradient can give it a value,
    and that value reflects those later commits alone.
    """
    if count <= 0:
        raise ArithmeticError('cannot update with an empty window')
    rate = config.learning_rate
    shrink = config.l1
    step = {}
    for index, value in derivative.items():
        if not isfinite(value):
            raise ArithmeticError('nonfinite gradient')
        index = _feature_index(index, weights)
        step[index] = step.get(index, 0.0) + rate * value / count
    features = weights.feature_map
    # Every currently-nonzero feature weight is shrunk, even with no derivative.
    for index in features:
        step.setdefault(index, 0.0)
    updated = {}
    for index, change in step.items():
        if index == -1:
            continue
        value = features.get(index, 0.0) - change
        if not isfinite(value):
            raise ArithmeticError('nonfinite optimizer state')
        if value > shrink:
            updated[index] = value - shrink
        elif value < -shrink:
            updated[index] = value + shrink
        else:
            updated[index] = 0.0
    intercept = weights.intercept - step.get(-1, 0.0)
    if not isfinite(intercept):
        raise ArithmeticError('nonfinite optimizer state')
    return SparseWeights(updated, intercept, weights.dimension)


def _feature_index(index, weights):
    # The intercept may be addressed either as -1 or as the declared dimension;
    # both normalize to the -1 accumulator slot.
    if index == -1 or (weights.dimension is not None and index == weights.dimension):
        return -1
    return index
