"""Training lifecycle for L1 proximal (sparse) regression.

This mirrors :mod:`stepjournal.engine` boundary for boundary: the same seeded
shuffle, short final batches, cross-epoch accumulation windows, and cursor
validation.  Everything that would otherwise be proportional to the declared
feature dimension is replaced by per-present-coordinate storage.
"""

from collections.abc import Mapping, Sequence

from .cursor_codec import decode_cursor
from .random_source import seeded
from .randomness import restore_random
from .sample_order import fresh_order
from .schedule import take_batch
from .sparse_codec import encode_sparse_state
from .sparse_config import SparseConfig
from .sparse_data import SparseDataset, feature_target, is_sparse_dataset, row_entries
from .sparse_identities import sparse_config_identity, sparse_data_identity
from .sparse_model import mean_sparse_loss, predict_sparse
from .sparse_progress import SparseProgress
from .sparse_state import SparseState
from .sparse_update import process_sparse_batch


class SparseTrainingRun:
    """L1 proximal regression over a sparsely represented, wide dataset."""

    def __new__(cls, dataset, config=None):
        # Only ``SparseTrainingRun`` itself is constructed here; subclasses
        # (e.g. a dispatch wrapper exposing the same name) return their own.
        return object.__new__(cls)

    def __init__(self, dataset, config=None):
        self.dataset = _as_sparse_dataset(dataset)
        self.config = _as_sparse_config(config)
        self.state = SparseState.initial(self.dataset.dimension)
        self.random = seeded(self.config.seed)
        self.order = fresh_order(len(self.dataset.samples), self.random)

    # -- training -------------------------------------------------------
    def advance(self, batches):
        if type(batches) is not int or batches < 0:
            raise ValueError('batches must be a nonnegative integer')
        for _ in range(batches):
            mark = self.random.getstate() if self.order.offset == len(self.order.indices) else None
            indices, order = take_batch(self.order, self.config.batch_size, self.random)
            try:
                state = process_sparse_batch(self.state, [self.dataset.samples[i] for i in indices], self.config)
            except ArithmeticError:
                if mark is not None:
                    self.random.setstate(mark)
                raise
            self.state, self.order = state, order
        return self.summary()

    # -- prediction -----------------------------------------------------
    def predict(self, sample):
        """Prediction for one sparse sample, ``(features, target)`` pair, or features.

        Missing coordinates contribute zero.  Only coordinates present in the
        sample and nonzero in the model are visited.
        """
        entries, _ = _prediction_row(sample)
        return predict_sparse(self.state.weights, entries)

    def predicts(self, samples):
        return tuple(self.predict(sample) for sample in samples)

    @property
    def weights(self):
        """The current weight view: feature weights plus an unshrunk intercept."""
        return self.state.weights

    @property
    def effective_weights(self):
        """Every nonzero weight as a ``{coordinate: value}`` mapping."""
        return dict(self.state.weights.items())

    @property
    def nonzero_weights(self):
        return len(self.state.weights)

    def summary(self):
        return sparse_summary(self)

    # -- persistence ----------------------------------------------------
    def data_identity(self):
        return sparse_data_identity(self.dataset)

    def config_identity(self):
        return sparse_config_identity(self.config)

    def snapshot(self):
        return {'mode': 'sparse', 'data': self.data_identity(), 'config': self.config_identity(),
                'state': encode_sparse_state(self.state, self.dataset.dimension),
                'cursor': _cursor_record(self.order), 'random': self.random.getstate()}

    def state_document(self):
        """The checkpoint ``state`` subtree on its own, for inspection."""
        return encode_sparse_state(self.state, self.dataset.dimension)

    def decode_cursor(self, document, batches):
        return decode_cursor(document, len(self.dataset.samples), self.config.batch_size, batches)

    @staticmethod
    def restore_random(record):
        return restore_random(record)

    @classmethod
    def resume(cls, dataset, config, document):
        from .sparse_restore import resume_sparse
        return resume_sparse(cls(dataset, config), document)


def sparse_summary(run):
    state, order = run.state, run.order
    return SparseProgress(state.batches, state.updates, state.pending.examples, order.epoch, order.offset,
                          mean_sparse_loss(state.weights, row_entries(run.dataset.samples)))


def _cursor_record(order):
    return {'epoch': order.epoch, 'offset': order.offset, 'indices': order.indices}


def _prediction_row(sample):
    """Features for a sample, a ``(features, target)`` pair, or bare features."""
    from .sparse_data import SparseSample, feature_entries
    if isinstance(sample, SparseSample):
        return sample.features, sample.target
    if hasattr(sample, 'features'):
        return feature_entries(sample.features), getattr(sample, 'target', None)
    if isinstance(sample, Mapping):
        return feature_entries(sample), None
    if isinstance(sample, (tuple, list)) and len(sample) == 2 and not isinstance(sample[0], (int, float)):
        return feature_entries(sample[0]), sample[1]
    return feature_entries(sample), None


def _as_sparse_dataset(dataset):
    if is_sparse_dataset(dataset):
        return dataset
    if isinstance(dataset, Sequence) and not isinstance(dataset, str):
        # A bare sequence of samples with an inferred declared dimension.
        return SparseDataset(dataset)
    raise TypeError('sparse training requires a SparseDataset')


def _as_sparse_config(config):
    if config is None:
        return SparseConfig()
    if isinstance(config, SparseConfig):
        return config
    from .config import TrainingConfig
    if isinstance(config, TrainingConfig):
        # Reuse dense settings at the same gradient scale; sparse mode still
        # never applies momentum and invents no L1 strength.
        return SparseConfig.from_dense(config)
    if hasattr(config, 'learning_rate'):
        return SparseConfig(config.seed, config.batch_size, config.accumulation, config.learning_rate,
                            getattr(config, 'l1', 0.0))
    raise TypeError('sparse training requires a SparseConfig')
