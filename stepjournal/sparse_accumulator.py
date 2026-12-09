from dataclasses import dataclass


@dataclass(frozen=True, init=False)
class SparseAccumulator:
    """A sparsely stored, partial sum of gradient contributions.

    ``gradient`` maps every coordinate that appeared in the accumulated window
    (plus ``-1`` for the intercept) to its summed derivative.
    """

    gradient: dict
    batches: int
    examples: int

    def __init__(self, gradient=None, batches=0, examples=0):
        object.__setattr__(self, 'gradient', dict(gradient or {}))
        object.__setattr__(self, 'batches', batches)
        object.__setattr__(self, 'examples', examples)

    @classmethod
    def empty(cls):
        return cls({}, 0, 0)

    def add(self, values, examples):
        merged = dict(self.gradient)
        for index, value in values.items():
            merged[index] = merged.get(index, 0.0) + value
        merged = {index: value for index, value in merged.items() if value != 0.0}
        merged = {index: merged[index] for index in sorted(merged)}
        return SparseAccumulator(merged, self.batches + 1, self.examples + examples)
