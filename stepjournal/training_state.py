from dataclasses import dataclass
from .accumulator import Accumulator
from .subjects import SubjectGradient


@dataclass(frozen=True)
class TrainingState:
    weights: tuple[float, ...]
    velocity: tuple[float, ...]
    pending: Accumulator
    updates: int = 0
    batches: int = 0
    subjects: tuple[SubjectGradient, ...] = ()

    @classmethod
    def initial(cls, dimension):
        zero = (0.0,) * dimension
        return cls(zero, zero, Accumulator.empty(dimension))
