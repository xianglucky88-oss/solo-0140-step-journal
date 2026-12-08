"""Deterministic plan for one uncommitted accumulation window.

A window is exactly ``config.accumulation`` consecutive microbatches of the
global sampling schedule.  The schedule (shuffle permutations, cursor and the
RNG state used to draw epoch permutations) is the same deterministic sequence
driven by :class:`stepjournal.engine.TrainingRun.advance`, so a window plan
fixes, for every slot:

* the ordered logical sample identities (dataset indices) of the microbatch;
* the window-start weights every worker gradient must be evaluated against;
* the exact canonical summation order used at commit time.

All arithmetic helpers here replay the existing serial transition
(:func:`stepjournal.update.process_batch`) without changing its floating
point operation order.
"""

from dataclasses import asdict, dataclass
from random import Random

from .identities import config_identity, data_identity
from .accumulator import Accumulator
from .sample_order import fresh_order
from .optimizer import momentum_step
from .schedule import take_batch
from .training_state import TrainingState


@dataclass(frozen=True)
class TaskPlan:
    """One microbatch slot inside a window."""

    slot: int
    indices: tuple[int, ...]

    @property
    def examples(self):
        return len(self.indices)

    @property
    def sample_ids(self):
        """Stable logical-sample labels for this microbatch.

        The dataset identity is bound on :class:`WindowPlan`; within that
        dataset the logical sample is its ordered position.
        """
        return tuple(f'#{index}' for index in self.indices)


@dataclass(frozen=True)
class WindowPlan:
    """The immutable description of one accumulation window."""

    seq: int
    window_id: str
    data_id: str
    config_id: str
    dimension: int
    accumulation: int
    batch_size: int
    base_weights: tuple[float, ...]
    base_velocity: tuple[float, ...]
    base_updates: int
    base_batches: int
    start_cursor: object
    start_random: tuple
    tasks: tuple[TaskPlan, ...]
    next_cursor: object
    next_random: tuple

    @property
    def expected_examples(self):
        return sum(task.examples for task in self.tasks)

    @property
    def sample_sequence(self):
        """Flattened logical sample identities in canonical microbatch order."""
        return tuple(index for task in self.tasks for index in task.indices)

    def task(self, slot):
        return self.tasks[slot]


def generator_from_state(state):
    """Rebuild a :class:`random.Random` from a persisted ``getstate`` tuple."""
    generator = Random(0)
    generator.setstate((state[0], tuple(state[1]), state[2]))
    return generator


def replay_schedule(size, config, batches):
    """Replay ``batches`` microbatches from the configured seed.

    Returns the resulting :class:`SampleOrder` and random state.  This is the
    exact sampling progression of a fresh :class:`~stepjournal.engine.TrainingRun`
    before any gradient arithmetic.
    """
    generator = Random(config.seed)
    order = fresh_order(size, generator)
    for _ in range(batches):
        _indices, order = take_batch(order, config.batch_size, generator)
    return order, generator.getstate()


def plan_from_boundary(*, window_id, seq, dataset, config, base_weights,
                       base_velocity, base_updates, base_batches,
                       start_cursor, start_random):
    """Enumerate the ``config.accumulation`` slots starting at a boundary."""
    data_id = data_identity(dataset)
    config_id = config_identity(config)
    dimension = len(base_weights)
    generator = generator_from_state(start_random)
    order = start_cursor
    tasks = []
    for slot in range(config.accumulation):
        indices, order = take_batch(order, config.batch_size, generator)
        tasks.append(TaskPlan(slot=slot, indices=tuple(indices)))
    return WindowPlan(
        seq=seq, window_id=window_id, data_id=data_id, config_id=config_id,
        dimension=dimension, accumulation=config.accumulation,
        batch_size=config.batch_size, base_weights=tuple(base_weights),
        base_velocity=tuple(base_velocity), base_updates=base_updates,
        base_batches=base_batches, start_cursor=start_cursor,
        start_random=start_random, tasks=tuple(tasks), next_cursor=order,
        next_random=generator.getstate())


def build_window_plan(run, window_id=None):
    """Enumerate the next window from a run parked at an update boundary.

    The source run is not mutated: a private RNG clone walks the schedule so
    that the plan's post-window cursor and random state are exactly what the
    serial loop would reach after consuming the same microbatches.
    """
    config = run.config
    pending = run.state.pending
    if pending.batches != 0 or pending.examples != 0:
        raise ValueError('a handoff window starts at an accumulation boundary '
                         '(the pending accumulator must be empty)')
    if type(config.accumulation) is not int or config.accumulation < 1:
        raise ValueError('invalid accumulation setting')

    seq = run.state.updates
    plan_id = window_id or f'window-{seq}'
    return plan_from_boundary(
        window_id=plan_id, seq=seq, dataset=run.dataset, config=config,
        base_weights=run.state.weights, base_velocity=run.state.velocity,
        base_updates=run.state.updates, base_batches=run.state.batches,
        start_cursor=run.order, start_random=run.random.getstate())


def build_adopted_plan(run, window_id=None):
    """Build the full canonical plan for a window a serial node died inside.

    The run may already have consumed ``k = pending.batches`` microbatches of
    the window.  The window-start sampling state is reconstructed by replaying
    the deterministic schedule up to the window boundary (``updates`` full
    windows), and the run's live cursor/RNG are checked against the replay at
    ``boundary + k``.  Returns ``(plan, prefix_slots)`` where ``prefix_slots``
    is the number of serial microbatches already processed in canonical order.
    """
    config = run.config
    pending = run.state.pending
    k = pending.batches
    if k == 0:
        return build_window_plan(run, window_id=window_id), 0
    if not 0 < k < config.accumulation:
        raise ValueError('cannot adopt a window with an invalid pending batch count')
    boundary_batches = run.state.updates * config.accumulation
    boundary_order, boundary_random = replay_schedule(
        len(run.dataset.samples), config, boundary_batches)
    live_order, live_random = replay_schedule(
        len(run.dataset.samples), config, boundary_batches + k)
    if live_order != run.order or live_random != run.random.getstate():
        raise ValueError('serial run cursor/random state cannot be replayed from its seed')
    seq = run.state.updates
    plan_id = window_id or f'window-{seq}'
    plan = plan_from_boundary(
        window_id=plan_id, seq=seq, dataset=run.dataset, config=config,
        base_weights=run.state.weights, base_velocity=run.state.velocity,
        base_updates=run.state.updates, base_batches=boundary_batches,
        start_cursor=boundary_order, start_random=boundary_random)
    if len(plan.tasks) != config.accumulation:
        raise RuntimeError('adopted window plan has wrong slot count')
    return plan, k


def accumulate_contributions(plan, gradients):
    """Combine accepted slot gradients in canonical slot order.

    ``gradients`` maps each slot to the raw per-microbatch gradient computed
    against :attr:`WindowPlan.base_weights`.  The addition sequence mirrors
    :meth:`Accumulator.add` in serial microbatch order, which keeps the
    accumulated pre-normalization gradient bit-identical to serial training.
    """
    accumulator = Accumulator.empty(plan.dimension)
    examples = 0
    batches = 0
    for slot in range(plan.accumulation):
        gradient = tuple(gradients[slot])
        if len(gradient) != plan.dimension:
            raise ValueError(f'gradient for slot {slot} has wrong dimension')
        task = plan.tasks[slot]
        accumulator = accumulator.add(gradient, task.examples)
        examples += task.examples
        batches += 1
    if accumulator.examples != examples or accumulator.batches != batches:
        raise RuntimeError('window accumulation bookkeeping disagreement')
    return accumulator


def finalize_window_state(plan, accumulator, config):
    """Apply the single window update exactly as ``process_batch`` does."""
    weights, velocity = momentum_step(
        plan.base_weights, plan.base_velocity,
        accumulator.gradient, accumulator.examples, config)
    return TrainingState(
        weights, velocity,
        Accumulator.empty(plan.dimension),
        plan.base_updates + 1,
        plan.base_batches + plan.accumulation,
    )


def build_committed_run(dataset, config, plan, state):
    """Construct a usable :class:`TrainingRun` at the committed boundary."""
    from .engine import TrainingRun

    run = TrainingRun(dataset, config)
    run.state = state
    run.order = plan.next_cursor
    run.random = generator_from_state(plan.next_random)
    return run


def plan_to_document(plan):
    return {
        'seq': plan.seq,
        'window_id': plan.window_id,
        'data_id': plan.data_id,
        'config_id': plan.config_id,
        'dimension': plan.dimension,
        'accumulation': plan.accumulation,
        'batch_size': plan.batch_size,
        'base_weights': list(plan.base_weights),
        'base_velocity': list(plan.base_velocity),
        'base_updates': plan.base_updates,
        'base_batches': plan.base_batches,
        'start_cursor': asdict(plan.start_cursor),
        'start_random': list(plan.start_random),
        'tasks': [{'slot': task.slot, 'indices': list(task.indices)} for task in plan.tasks],
        'next_cursor': asdict(plan.next_cursor),
        'next_random': list(plan.next_random),
    }


def plan_from_document(document):
    try:
        tasks = tuple(TaskPlan(slot=item['slot'], indices=tuple(item['indices']))
                      for item in document['tasks'])
        start_cursor = _cursor(document['start_cursor'])
        next_cursor = _cursor(document['next_cursor'])
        return WindowPlan(
            seq=document['seq'],
            window_id=document['window_id'],
            data_id=document['data_id'],
            config_id=document['config_id'],
            dimension=document['dimension'],
            accumulation=document['accumulation'],
            batch_size=document['batch_size'],
            base_weights=tuple(document['base_weights']),
            base_velocity=tuple(document['base_velocity']),
            base_updates=document['base_updates'],
            base_batches=document['base_batches'],
            start_cursor=start_cursor,
            start_random=document['start_random'],
            tasks=tasks,
            next_cursor=next_cursor,
            next_random=document['next_random'],
        )
    except (KeyError, TypeError, IndexError) as exc:
        raise ValueError('invalid handoff window plan') from exc


def _cursor(document):
    from .sample_order import SampleOrder

    return SampleOrder(epoch=document['epoch'], offset=document['offset'],
                      indices=tuple(document['indices']))
