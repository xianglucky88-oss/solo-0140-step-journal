from .config import TrainingConfig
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

    def advance(self, batches):
        if type(batches) is not int or batches < 0:
            raise ValueError('batches must be a nonnegative integer')
        for _ in range(batches):
            mark = self.random.getstate() if self.order.offset == len(self.order.indices) else None
            indices, order = take_batch(self.order, self.config.batch_size, self.random)
            try:
                state = process_batch(self.state, [self.dataset.samples[i] for i in indices], self.config)
            except ArithmeticError:
                if mark is not None:
                    self.random.setstate(mark)
                raise
            self.state, self.order = state, order
        return summary(self)

    def snapshot(self):
        return make_snapshot(self)

    def handoff(self, ledger, *, window_id=None):
        """Open a durable in-window handoff for the current boundary window.

        The run must be parked at an update boundary (empty pending
        accumulator), exactly as after :meth:`advance` completes a window.
        The returned :class:`~stepjournal.handoff.WindowHandoff` accepts
        out-of-order microbatch reports from replacement nodes; committing it
        yields a run equivalent to advancing ``config.accumulation`` batches
        serially.
        """
        from .handoff import WindowHandoff
        return WindowHandoff.create(self, ledger, window_id=window_id)

    @classmethod
    def resume(cls, dataset, config, document):
        return restore_run(cls(dataset, config), document)
