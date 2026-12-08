from dataclasses import asdict
from .identities import config_identity, data_identity


def make_snapshot(run):
    document = {'data': data_identity(run.dataset), 'config': config_identity(run.config),
                'state': asdict(run.state), 'cursor': asdict(run.order), 'random': run.random.getstate()}
    if run.mixed is not None:
        document['mixed'] = asdict(run.mixed)
    return document
