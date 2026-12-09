from dataclasses import asdict
from .identities import config_identity, data_identity


def make_snapshot(run):
    return {'data': data_identity(run.dataset), 'config': config_identity(run.config),
            'state': asdict(run.state), 'cursor': asdict(run.order), 'random': run.random.getstate(),
            'journal': run.journal.document()}
