from random import Random

from .identities import privacy_identity
from .restore import restore_run


def _restore_noise_random(record):
    if not isinstance(record, (list, tuple)) or len(record) != 3 or not isinstance(record[1], (list, tuple)):
        raise ValueError('invalid private random state')
    version, sequence, gaussian = record
    if type(version) is not int or version != 3 or len(sequence) != 624 + 1:
        raise ValueError('unsupported private random state')
    if any(type(x) is not int or not 0 <= x < 2**32 for x in sequence[:-1]):
        raise ValueError('invalid private random state words')
    if type(sequence[-1]) is not int or not 0 <= sequence[-1] <= 624:
        raise ValueError('invalid private random state position')
    if gaussian is not None and (type(gaussian) not in (int, float)):
        raise ValueError('invalid cached Gaussian state')
    generator = Random(0)
    generator.setstate((version, tuple(sequence), gaussian))
    return generator


def restore_private_run(run, document):
    try:
        if document.get('privacy') != run.privacy.identity():
            raise ValueError('checkpoint privacy configuration differs')
        if privacy_identity(run.privacy) is None or 'private_random' not in document:
            raise ValueError('private checkpoint requires a noise random state')
        noise_random = _restore_noise_random(document['private_random'])
    except (KeyError, TypeError, OverflowError) as exc:
        raise ValueError('invalid private checkpoint fields') from exc
    restore_run(run, document)
    run.noise_random = noise_random
    return run
