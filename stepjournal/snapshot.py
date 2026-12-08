from dataclasses import asdict
from .identities import config_identity, data_identity


def make_snapshot(run):
    snapshot = {'data': data_identity(run.dataset), 'config': config_identity(run.config),
                'state': asdict(run.state), 'cursor': asdict(run.order), 'random': run.random.getstate()}
    privacy = getattr(run, 'privacy', None)
    if privacy is not None:
        snapshot['privacy'] = privacy.identity()
        snapshot['private_random'] = run.noise_random.getstate()
    return snapshot
