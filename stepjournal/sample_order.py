from dataclasses import dataclass
from .shuffle import permutation


@dataclass(frozen=True)
class SampleOrder:
    epoch: int
    offset: int
    indices: tuple[int, ...]


def fresh_order(size, generator, epoch=0):
    return SampleOrder(epoch, 0, permutation(size, generator))
