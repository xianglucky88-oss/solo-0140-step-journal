from .sparse_codec import decode_sparse_state


def resume_sparse(run, document):
    try:
        if not isinstance(document, dict):
            raise ValueError('invalid checkpoint document')
        if document['data'] != run.data_identity() or document['config'] != run.config_identity():
            raise ValueError('checkpoint dataset or configuration identity differs')
        state = decode_sparse_state(document['state'], run.dataset.dimension, run.config)
        order = run.decode_cursor(document['cursor'], state.batches)
        random = run.restore_random(document['random'])
    except (KeyError, TypeError, OverflowError) as exc:
        raise ValueError('invalid checkpoint fields') from exc
    run.state, run.order, run.random = state, order, random
    return run
