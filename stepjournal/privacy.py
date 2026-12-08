"""Per-subject window clipping and independent-coordinate Gaussian noise.

A private window computes each subject's total gradient at the parameters that
opened the window, clips that total by its Euclidean norm (the intercept is one
of the coordinates), sums the clipped contributions, adds an independent
Gaussian draw to every coordinate, and divides by a fixed positive denominator.
The resulting derivative feeds the existing momentum reference, so the
published weights and velocity follow the same transition as non-private
training; only the derivative differs.
"""

from dataclasses import asdict, dataclass
from math import isfinite, sqrt

from .subjects import SubjectGradient


@dataclass(frozen=True)
class PrivacyConfig:
    clip_norm: float
    noise_scale: float
    denominator: int
    seed: int

    def __post_init__(self):
        if not isfinite(self.clip_norm) or self.clip_norm <= 0:
            raise ValueError('clip_norm must be a positive finite number')
        if not isfinite(self.noise_scale) or self.noise_scale < 0:
            raise ValueError('noise_scale must be a finite nonnegative number')
        if type(self.denominator) is not int or self.denominator <= 0:
            raise ValueError('denominator must be a positive integer')
        if type(self.seed) is not int:
            raise ValueError('privacy seed must be an integer')

    def identity(self):
        return asdict(self)


def clip_gradient(values, clip_norm):
    """Clip by Euclidean norm; vectors already within the limit keep their values."""

    norm = sqrt(sum(value * value for value in values))
    if norm <= clip_norm:
        return tuple(values)
    factor = clip_norm / norm
    return tuple(value * factor for value in values)


def private_window_step(window_subjects, dimension, privacy, noise_random):
    """Clip each subject's window total, add coordinate-wise Gaussian noise, normalize."""

    clipped = []
    for item in window_subjects:
        if not all(map(isfinite, item.gradient)):
            raise ArithmeticError('nonfinite subject gradient')
        clipped.append(SubjectGradient(item.subject, clip_gradient(item.gradient, privacy.clip_norm)))

    derivative = []
    for index in range(dimension):
        contribution = sum(item.gradient[index] for item in clipped)
        noisy = contribution + noise_random.gauss(0.0, privacy.noise_scale)
        derivative.append(noisy / privacy.denominator)
    if not all(map(isfinite, derivative)):
        raise ArithmeticError('nonfinite private derivative')
    return tuple(clipped), tuple(derivative)
