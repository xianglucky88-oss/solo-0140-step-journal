from .predictor import predict


def mean_loss(weights, dataset):
    return sum((predict(weights, r.features) - r.target) ** 2 for r in dataset.samples) / len(dataset.samples)
