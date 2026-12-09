"""Configuration for L1 proximal (sparse) regression."""

from math import isfinite


_ALIASES = ('l1_strength', 'shrinkage', 'regularization', 'strength')


class SparseConfig:
    """Configuration for L1 proximal (sparse) regression.

    ``l1`` is the per-commit shrink strength.  In the dense-equivalent reference
    a commit is

        w_j <- soft(w_j - learning_rate * mean_gradient_j, l1)
        b   <- b - learning_rate * mean_gradient_b

    so every feature weight receives the *same* configured L1 strength while the
    intercept is never shrunk.  Sparse mode has no momentum.

    ``l1_strength`` / ``shrinkage`` / ``regularization`` / ``strength`` are
    accepted as aliases for ``l1``.
    """

    __slots__ = ('seed', 'batch_size', 'accumulation', 'learning_rate', 'l1')

    def __init__(self, seed=19, batch_size=3, accumulation=3, learning_rate=0.04, l1=None, **aliases):
        if l1 is None:
            supplied = [aliases.pop(name) for name in _ALIASES if name in aliases]
            if len(supplied) > 1:
                raise TypeError('specify at most one L1 strength argument')
            l1 = supplied[0] if supplied else 0.0
        elif any(name in aliases for name in _ALIASES):
            raise TypeError('specify the L1 strength once')
        momentum = aliases.pop('momentum', 0.0)
        if aliases:
            raise TypeError(f'unexpected sparse configuration fields: {sorted(aliases)}')
        if momentum not in (0, 0.0, None):
            raise ValueError('sparse mode does not use momentum')
        if any(type(n) is not int for n in (seed, batch_size, accumulation)):
            raise ValueError('seed and batch settings must be integers')
        if min(batch_size, accumulation) < 1:
            raise ValueError('batch settings must be positive')
        if not isfinite(learning_rate) or learning_rate <= 0:
            raise ValueError('invalid optimizer configuration')
        if not isfinite(l1) or l1 < 0:
            raise ValueError('sparse regularization must be finite and nonnegative')
        self.seed, self.batch_size, self.accumulation = seed, batch_size, accumulation
        self.learning_rate, self.l1 = float(learning_rate), float(l1)

    # Accept alternative spellings when reading the attribute too.
    @property
    def l1_strength(self):
        return self.l1

    @property
    def shrinkage(self):
        return self.l1

    @property
    def regularization(self):
        return self.l1

    @property
    def strength(self):
        return self.l1

    @property
    def momentum(self):
        """Sparse mode has no momentum; exposed as zero for uniform inspection."""
        return 0.0

    @property
    def sparse(self):
        return True

    def as_dense(self):
        """The dense :class:`TrainingConfig` whose gradient scale matches."""
        from .config import TrainingConfig
        return TrainingConfig(self.seed, self.batch_size, self.accumulation, self.learning_rate)

    def identity_record(self):
        return {'seed': self.seed, 'batch_size': self.batch_size, 'accumulation': self.accumulation,
                'learning_rate': self.learning_rate, 'l1': self.l1}

    def replace(self, **changes):
        values = {name: getattr(self, name) for name in ('seed', 'batch_size', 'accumulation', 'learning_rate', 'l1')}
        values.update(changes)
        return SparseConfig(**values)

    def __eq__(self, other):
        if isinstance(other, SparseConfig):
            return self.identity_record() == other.identity_record()
        return NotImplemented

    def __hash__(self):
        return hash(tuple(self.identity_record().items()))

    def __repr__(self):
        return (f'SparseConfig(seed={self.seed!r}, batch_size={self.batch_size!r}, '
                f'accumulation={self.accumulation!r}, learning_rate={self.learning_rate!r}, l1={self.l1!r})')

    @classmethod
    def from_dense(cls, config, l1=0.0):
        return cls(config.seed, config.batch_size, config.accumulation, config.learning_rate, l1)
