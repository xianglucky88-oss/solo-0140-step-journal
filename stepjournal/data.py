from dataclasses import dataclass
from math import isfinite


@dataclass(frozen=True)
class Sample:
    features: tuple[float, ...]
    target: float

    def __post_init__(self):
        object.__setattr__(self, 'features', tuple(float(x) for x in self.features))
        object.__setattr__(self, 'target', float(self.target))


@dataclass(frozen=True)
class Dataset:
    samples: tuple[Sample, ...]

    def __post_init__(self):
        samples = tuple(self.samples)
        if not samples or any(not isinstance(row, Sample) for row in samples):
            raise ValueError('dataset requires at least one Sample')
        object.__setattr__(self, 'samples', samples)
        if not self.width:
            raise ValueError('empty training dataset')
        for row in self.samples:
            if len(row.features) != self.width or not all(map(isfinite, (*row.features, row.target))):
                raise ValueError('training data must be finite and rectangular')

    @property
    def width(self):
        return len(self.samples[0].features)
