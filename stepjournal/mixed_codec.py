from .mixed import MixedState
from .wire_fields import integer, vector


def decode_mixed(data, dimension, batches, config):
    """Validate and reconstruct mixed precision bookkeeping from a snapshot."""
    mixed_config = config.mixed_precision
    scale = integer(data, 'scale', minimum=1)
    if scale & (scale - 1) or not mixed_config.minimum_scale <= scale <= mixed_config.maximum_scale:
        raise ValueError('invalid mixed precision scale')
    successes = integer(data, 'successes')
    if not 0 <= successes < mixed_config.growth_interval:
        raise ValueError('mixed precision success counter out of range')
    skips, commits = integer(data, 'skips'), integer(data, 'commits')
    window_batches = integer(data, 'batches')
    examples = integer(data, 'examples')
    pending = vector(data, 'pending', dimension)
    growth_due = data['growth_due']
    if type(growth_due) is not bool:
        raise ValueError('invalid mixed precision growth flag')

    if not 0 <= window_batches < config.accumulation:
        raise ValueError('mixed precision window must stay below its accumulation target')
    if not window_batches <= examples <= window_batches * config.batch_size:
        raise ValueError('invalid mixed precision pending example count')
    if not window_batches and (examples or any(pending)):
        raise ValueError('closed mixed precision window must be empty')
    if growth_due and window_batches:
        raise ValueError('armed scale growth can only await a closed window')
    # Each commit consumes exactly one full window; skips and commits never exceed progress.
    if commits * config.accumulation > batches or skips > batches or \
            commits + skips > batches or window_batches > batches:
        raise ValueError('mixed precision counters disagree with batch progress')
    if not window_batches:
        consumed_by_commits = commits * config.accumulation
        if consumed_by_commits > batches or batches - consumed_by_commits < skips:
            raise ValueError('mixed precision window accounting disagrees with batch progress')
    if growth_due and successes:
        raise ValueError('armed growth must clear the success counter')
    return MixedState(scale, successes, skips, commits, pending, window_batches, examples, growth_due)
