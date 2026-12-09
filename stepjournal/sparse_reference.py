"""Dense reference of the sparse L1 proximal update, for equivalence checks.

This module is *not* used by the sparse path at runtime; it reimplements the
sparse mode's exact update rule over a dense weight vector so verification can
confirm that sparse results match a naive implementation of the same intent.
"""

from math import isfinite


def reference_update(weights, derivative, count, config):
    """One dense-equivalent commit: mean square-error gradient scaled by lr, then L1 shrink.

    ``weights`` is a dense list of ``dimension`` feature weights plus an
    intercept in the final slot.  ``derivative`` is the window-summed gradient in
    the same layout.  Returns a new dense list; the intercept is not shrunk.
    """
    if count <= 0:
        raise ArithmeticError('cannot update with an empty window')
    if len(derivative) != len(weights):
        raise ValueError('gradient and weight dimensions disagree')
    rate = config.learning_rate
    shrink = config.l1
    next_weights = []
    for index, weight in enumerate(weights[:-1]):
        value = weight - rate * derivative[index] / count
        if not isfinite(value):
            raise ArithmeticError('nonfinite optimizer state')
        if value > shrink:
            value -= shrink
        elif value < -shrink:
            value += shrink
        else:
            value = 0.0
        next_weights.append(value)
    intercept = weights[-1] - rate * derivative[-1] / count
    if not isfinite(intercept):
        raise ArithmeticError('nonfinite optimizer state')
    return next_weights + [intercept]
