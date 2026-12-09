def predict_sparse(weights, entries):
    """Return ``sum(w[i] * x[i]) + intercept`` without touching missing coordinates.

    ``entries`` is the sample's zero-omitting ``(coordinate, value)`` sequence.
    Missing coordinates contribute exactly zero, so only stored entries are
    visited no matter how wide the declared dimension is.  Products are summed
    first and the intercept added last, matching the dense reference's order
    (the zero features in between leave the running sum untouched).
    """
    total = 0.0
    for index, value in entries:
        total += weights[index] * value
    return total + weights[-1]


def sparse_residual(weights, entries, target):
    return predict_sparse(weights, entries) - target


def sparse_gradient(weights, rows):
    """Residual-squared gradient summed over ``rows``, keyed by present coordinate.

    ``rows`` are ``(entries, target)`` pairs.  Only coordinates that appear in
    the rows can receive a nonzero feature derivative, so the accumulator never
    allocates the declared dimension.
    """
    totals = {}
    intercept = 0.0
    for entries, target in rows:
        residual = sparse_residual(weights, entries, target)
        for index, value in entries:
            totals[index] = totals.get(index, 0.0) + residual * value
        intercept += residual
    result = {index: value for index, value in totals.items() if value != 0.0}
    if intercept != 0.0:
        result[-1] = intercept
    return result


def mean_sparse_loss(weights, rows):
    """Mean squared error over ``(entries, target)`` rows."""
    total = 0.0
    for entries, target in rows:
        total += sparse_residual(weights, entries, target) ** 2
    return total / len(rows)
