def momentum_step(weights, velocity, derivative, count, config):
    next_velocity = tuple(config.momentum * v + g / count for v, g in zip(velocity, derivative, strict=True))
    next_weights = tuple(w - config.learning_rate * v for w, v in zip(weights, next_velocity, strict=True))
    return next_weights, next_velocity
