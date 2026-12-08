from .cursor_codec import decode_cursor
from .identities import config_identity, data_identity
from .mixed_codec import decode_mixed
from .randomness import restore_random
from .state_codec import decode_state


def restore_run(run, document):
    try:
        if document['data'] != data_identity(run.dataset) or document['config'] != config_identity(run.config):
            raise ValueError('checkpoint dataset or configuration identity differs')
        state = decode_state(document['state'], run.dataset.width + 1, run.config)
        order = decode_cursor(document['cursor'], len(run.dataset.samples), run.config.batch_size, state.batches)
        random = restore_random(document['random'])
        if run.config.mixed_precision is None:
            if 'mixed' in document:
                raise ValueError('mixed precision state cannot restore into a single precision run')
            mixed = None
        else:
            mixed = decode_mixed(document['mixed'], run.dataset.width + 1, state.batches, run.config)
    except (KeyError, TypeError, OverflowError) as exc:
        raise ValueError('invalid checkpoint fields') from exc
    run.state, run.order, run.random, run.mixed = state, order, random, mixed
    return run
