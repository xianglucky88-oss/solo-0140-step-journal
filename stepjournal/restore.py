from .cursor_codec import decode_cursor
from .identities import config_identity, data_identity
from .journal import TrainingJournal
from .randomness import restore_random
from .state_codec import decode_state


def restore_run(run, document, *, offline=False):
    try:
        has_journal = 'journal' in document
        if document['config'] != config_identity(run.config):
            raise ValueError('checkpoint dataset or configuration identity differs')
        sample_count = len(document['cursor']['indices'])
        if offline:
            if not has_journal:
                raise ValueError('offline resume requires an embedded training journal')
            if len(run.dataset.samples) != sample_count:
                raise ValueError('offline resume requires a dataset with the original sample count')
        elif document['data'] != data_identity(run.dataset):
            raise ValueError('checkpoint dataset or configuration identity differs')
        state = decode_state(document['state'], run.dataset.width + 1, run.config)
        order = decode_cursor(document['cursor'], sample_count, run.config.batch_size, state.batches)
        random = restore_random(document['random'])
        journal = TrainingJournal.from_document(document['journal'], run.dataset.width) if has_journal else TrainingJournal()
    except (KeyError, TypeError, OverflowError) as exc:
        raise ValueError('invalid checkpoint fields') from exc
    if has_journal:
        _check_journal(journal, state)
    run.state, run.order, run.random, run.journal = state, order, random, journal
    return run


def _check_journal(journal, state):
    recorded_batches = sum(len(window.batches) for window in journal.windows) + len(journal.active)
    if recorded_batches != state.batches:
        raise ValueError('training journal does not match the checkpoint batch count')
    if len(journal.active) != state.pending.batches:
        raise ValueError('training journal does not match the pending window depth')
    if state.pending.examples != sum(len(batch) for batch in journal.active):
        raise ValueError('training journal does not match the active accumulation window')
