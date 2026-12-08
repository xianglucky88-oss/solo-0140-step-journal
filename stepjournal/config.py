from dataclasses import dataclass
from math import isfinite


@dataclass(frozen=True)
class TrainingConfig:
    seed: int = 19
    batch_size: int = 3
    accumulation: int = 3
    learning_rate: float = 0.04
    momentum: float = 0.8

    def __post_init__(self):
        if any(type(n) is not int for n in (self.seed, self.batch_size, self.accumulation)):
            raise ValueError('seed and batch settings must be integers')
        if min(self.batch_size, self.accumulation) < 1:
            raise ValueError('batch settings must be positive')
        if not isfinite(self.learning_rate) or self.learning_rate <= 0 or not 0 <= self.momentum < 1:
            raise ValueError('invalid optimizer configuration')
