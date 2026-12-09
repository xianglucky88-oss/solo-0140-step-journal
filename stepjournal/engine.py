from .config import TrainingConfig
from .journal import TrainingJournal
from .progress import summary
from .random_source import seeded
from .restore import restore_run
from .sample_order import fresh_order
from .schedule import take_batch
from .snapshot import make_snapshot
from .training_state import TrainingState
from .update import process_batch


class TrainingRun:
    def __init__(self, dataset, config=TrainingConfig()):
        self.dataset, self.config = dataset, config
        self.state = TrainingState.initial(dataset.width + 1)
        self.random = seeded(config.seed)
        self.order = fresh_order(len(dataset.samples), self.random)
        self.journal = TrainingJournal()
        self.last_batch_indices = ()

    def advance(self, batches):
        if type(batches) is not int or batches < 0:
            raise ValueError('batches must be a nonnegative integer')
        for _ in range(batches):
            mark = self.random.getstate() if self.order.offset == len(self.order.indices) else None
            indices, order = take_batch(self.order, self.config.batch_size, self.random)
            rows = [self.dataset.samples[i] for i in indices]
            try:
                state = process_batch(self.state, rows, self.config)
            except ArithmeticError:
                if mark is not None:
                    self.random.setstate(mark)
                raise
            self.journal.record_batch(rows)
            if state.updates != self.state.updates:
                self.journal.close_window()
            self.state, self.order = state, order
            self.last_batch_indices = tuple(indices)
        return summary(self)

    def snapshot(self):
        return make_snapshot(self)

    @classmethod
    def resume(cls, dataset, config, document, *, offline=False):
        return restore_run(cls(dataset, config), document, offline=offline)
