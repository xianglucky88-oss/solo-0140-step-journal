def predict(weights, features):
    return sum(w * x for w, x in zip(weights[:-1], features, strict=True)) + weights[-1]
