from dataclasses import dataclass


def _power_of_two(value):
    if type(value) is not int or value < 1 or value & (value - 1):
        raise ValueError('mixed precision scale bounds must be positive integer powers of two')
    return value


@dataclass(frozen=True)
class MixedPrecisionConfig:
    """Loss-scaling settings for the optional binary16 communication link.

    ``initial_scale``, ``minimum_scale`` and ``maximum_scale`` are positive
    integer powers of two that are all representable in binary32. The scale is
    doubled (for the next window) once per ``growth_interval`` consecutive
    committed windows and halved whenever a window overflows, always staying
    within the bounds.
    """

    initial_scale: int
    minimum_scale: int
    maximum_scale: int
    growth_interval: int

    def __post_init__(self):
        for value in (self.initial_scale, self.minimum_scale, self.maximum_scale):
            _power_of_two(value)
            if value > 2 ** 127:
                raise ValueError('mixed precision scale must be representable in binary32')
        if type(self.growth_interval) is not int or self.growth_interval < 1:
            raise ValueError('growth interval must be a positive integer')
        if not self.minimum_scale <= self.initial_scale <= self.maximum_scale:
            raise ValueError('mixed precision scale bounds must bracket the initial scale')


@dataclass(frozen=True)
class MixedState:
    """Loss-scaling bookkeeping for a single mixed precision training run."""

    scale: int
    successes: int = 0
    skips: int = 0
    commits: int = 0
    # Scaled binary32 accumulation of the half-link gradients of the open window.
    pending: tuple[float, ...] = ()
    batches: int = 0
    examples: int = 0
    # Set when the growth interval is reached; the next opened window doubles.
    growth_due: bool = False

    @classmethod
    def initial(cls, dimension, config):
        return cls(config.initial_scale, pending=(0.0,) * dimension)
