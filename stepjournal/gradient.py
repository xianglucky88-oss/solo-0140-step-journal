from .predictor import predict


def gradient(weights, rows):
    totals = [0.0] * len(weights)
    for row in rows:
        residual = predict(weights, row.features) - row.target
        for i, feature in enumerate(row.features):
            totals[i] += residual * feature
        totals[-1] += residual
    return tuple(totals)
