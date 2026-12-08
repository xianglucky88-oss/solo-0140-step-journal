from dataclasses import dataclass


@dataclass(frozen=True)
class Accumulator:
    gradient: tuple[float, ...]
    batches: int = 0
    examples: int = 0

    @classmethod
    def empty(cls, dimension):
        return cls((0.0,) * dimension)

    def add(self, values, examples):
        total = tuple(a + b for a, b in zip(self.gradient, values, strict=True))
        return Accumulator(total, self.batches + 1, self.examples + examples)
