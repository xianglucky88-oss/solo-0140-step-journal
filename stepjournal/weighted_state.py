from dataclasses import dataclass
from .predictor import predict


@dataclass(frozen=True)
class ConditionAccumulator:
    gradient: tuple[tuple[float, ...], ...]
    squares: tuple[float, ...]
    counts: tuple[int, ...]
    batches: int = 0

    @classmethod
    def empty(cls, conditions, dimension):
        return cls(((0.0,) * dimension,) * conditions, (0.0,) * conditions, (0,) * conditions)

    @property
    def examples(self):
        return sum(self.counts)

    def add(self, weights, rows, conditions):
        gradient = [list(group) for group in self.gradient]
        squares = list(self.squares)
        counts = list(self.counts)
        for row, condition in zip(rows, conditions, strict=True):
            residual = predict(weights, row.features) - row.target
            group = gradient[condition]
            for index, feature in enumerate(row.features):
                group[index] += residual * feature
            group[-1] += residual
            squares[condition] += residual * residual
            counts[condition] += 1
        return ConditionAccumulator(tuple(tuple(group) for group in gradient),
                                    tuple(squares), tuple(counts), self.batches + 1)


@dataclass(frozen=True)
class WeightedState:
    weights: tuple[float, ...]
    velocity: tuple[float, ...]
    pending: ConditionAccumulator
    allocation: tuple[int, ...]
    updates: int = 0
    batches: int = 0

    @classmethod
    def initial(cls, dimension, order):
        zero = (0.0,) * dimension
        return cls(zero, zero, ConditionAccumulator.empty(len(order.conditions), dimension), tuple(order.initial))


@dataclass(frozen=True)
class CommitRecord:
    update: int
    batches: int
    counts: tuple[int, ...]
    risks: tuple[float | None, ...]
    allocation: tuple[int, ...]
    transferred: int
    gradient: tuple[float, ...]
    weights: tuple[float, ...]
    velocity: tuple[float, ...]
