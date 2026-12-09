from dataclasses import dataclass, replace

from .sparse_accumulator import SparseAccumulator
from .sparse_data import SparseWeights


@dataclass(frozen=True, init=False)
class SparseState:
    """Weights, a pending sparse gradient window, and progress counters.

    ``pending`` mirrors the dense :class:`Accumulator` name so callers can
    inspect a sparse run through the same attributes (``pending.examples``,
    ``pending.batches``).  Sparse mode never uses momentum, so ``velocity``
    reads as an all-zero view rather than a stored vector.
    """

    weights: SparseWeights
    pending: SparseAccumulator
    updates: int
    batches: int

    def __init__(self, weights, pending=None, updates=0, batches=0):
        object.__setattr__(self, 'weights', weights)
        object.__setattr__(self, 'pending', pending if pending is not None else SparseAccumulator.empty())
        object.__setattr__(self, 'updates', updates)
        object.__setattr__(self, 'batches', batches)

    def replace(self, **changes):
        return replace(self, **changes)

    @classmethod
    def initial(cls, dimension):
        return cls(SparseWeights((), 0.0, dimension))

    @property
    def accumulated(self):
        return self.pending

    @property
    def velocity(self):
        """Sparse mode carries no momentum; this view is always zero."""
        return SparseWeights((), 0.0, self.weights.dimension)
