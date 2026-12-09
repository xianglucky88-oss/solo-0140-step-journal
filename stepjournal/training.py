"""The public training entry point, selecting dense or sparse mode by data.

Existing dense runs keep their behaviour and checkpoint format unchanged.
Supplying a :class:`~stepjournal.sparse_data.SparseDataset` (or declaring an
unmaterialized dimension) selects the L1 proximal sparse path, whose snapshot
format is likewise versioned and disjoint from the dense format.
"""

from .engine import TrainingRun as DenseTrainingRun
from .sparse_engine import SparseTrainingRun
from .sparse_data import SparseDataset, is_sparse_dataset


class TrainingRun:
    """Train a linear regression model; dense by default, sparse when selected.

    ``TrainingRun(data, config)`` on a :class:`~stepjournal.data.Dataset`
    returns a dense run identical to the historical implementation.
    ``TrainingRun(data, config)`` on a :class:`SparseDataset` returns a
    :class:`SparseTrainingRun`; both expose ``advance``, ``snapshot``,
    ``resume``, and prediction, so callers can switch representation without
    changing orchestration code.
    """

    def __new__(cls, dataset, config=None):
        if is_sparse_dataset(dataset):
            return SparseTrainingRun(dataset, config)
        return DenseTrainingRun(dataset, config) if config is not None else DenseTrainingRun(dataset)
