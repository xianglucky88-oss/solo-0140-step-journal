from dataclasses import asdict
from .config import TrainingConfig
from .cursor_codec import decode_cursor
from .identities import config_identity, data_identity, work_order_identity
from .progress import summary
from .random_source import seeded
from .randomness import restore_random
from .sample_order import fresh_order
from .schedule import take_batch
from .weighted_codec import decode_commits, decode_state
from .weighted_state import WeightedState
from .weighted_update import process_batch


class WeightedTrainingRun:
    def __init__(self, dataset, order, config=TrainingConfig()):
        if len(order.assignment) != len(dataset.samples):
            raise ValueError('work order assignment must cover every sample')
        self.dataset, self.work_order, self.config = dataset, order, config
        self.state = WeightedState.initial(dataset.width + 1, order)
        self.random = seeded(config.seed)
        self.order = fresh_order(len(dataset.samples), self.random)
        self.commits = ()

    def advance(self, batches):
        if type(batches) is not int or batches < 0:
            raise ValueError('batches must be a nonnegative integer')
        for _ in range(batches):
            mark = self.random.getstate() if self.order.offset == len(self.order.indices) else None
            indices, order = take_batch(self.order, self.config.batch_size, self.random)
            try:
                state, commit = process_batch(self.state,
                                              [self.dataset.samples[i] for i in indices],
                                              [self.work_order.assignment[i] for i in indices],
                                              self.config, self.work_order)
            except ArithmeticError:
                if mark is not None:
                    self.random.setstate(mark)
                raise
            self.state, self.order = state, order
            if commit is not None:
                self.commits = (*self.commits, commit)
        return summary(self)

    def snapshot(self):
        state = self.state
        return {'data': data_identity(self.dataset),
                'config': config_identity(self.config),
                'work_order': work_order_identity(self.work_order),
                'state': {'weights': list(state.weights),
                          'velocity': list(state.velocity),
                          'allocation': list(state.allocation),
                          'updates': state.updates,
                          'batches': state.batches,
                          'pending': {'gradient': [list(group) for group in state.pending.gradient],
                                      'squares': list(state.pending.squares),
                                      'counts': list(state.pending.counts),
                                      'batches': state.pending.batches}},
                'cursor': asdict(self.order),
                'random': self.random.getstate(),
                'commits': [asdict(commit) for commit in self.commits]}

    @classmethod
    def resume(cls, dataset, order, config, document):
        run = cls(dataset, order, config)
        try:
            if document['data'] != data_identity(run.dataset) or document['config'] != config_identity(run.config):
                raise ValueError('checkpoint dataset or configuration identity differs')
            if document['work_order'] != work_order_identity(order):
                raise ValueError('checkpoint work order identity differs')
            state = decode_state(document['state'], run.dataset.width + 1, run.config, order)
            commits = decode_commits(document['commits'], run.config, order, run.dataset.width + 1)
            if state.updates != len(commits):
                raise ValueError('commit journal and optimizer counts disagree')
            if state.allocation != (commits[-1].allocation if commits else tuple(order.initial)):
                raise ValueError('commit journal and allocation disagree')
            cursor = decode_cursor(document['cursor'], len(run.dataset.samples), run.config.batch_size, state.batches)
            random = restore_random(document['random'])
        except (KeyError, TypeError, OverflowError) as exc:
            raise ValueError('invalid checkpoint fields') from exc
        run.state, run.order, run.random, run.commits = state, cursor, random, commits
        return run
