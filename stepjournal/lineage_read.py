from .json_codec import decode
from .snapshots_delta import apply_snapshot_delta, digest_snapshot


class InvalidLineage(ValueError):
    """A stored commit cannot be reconstructed with its recorded identity."""


def lineage_history(db, revision):
    while revision is not None:
        row = db.execute('SELECT revision, parent, batch, kind, digest, payload FROM training_revision WHERE revision=?',
                         (revision,)).fetchone()
        if row is None or (row[1] is not None and row[1] >= revision):
            raise InvalidLineage(f'invalid checkpoint ancestry at {revision}')
        yield row
        revision = row[1]


def restore_snapshot(db, revision):
    chain = []
    for row in lineage_history(db, revision):
        chain.append(row)
        if row[3] == 'full':
            break
    if not chain or chain[-1][3] != 'full':
        raise InvalidLineage('checkpoint chain is missing its full snapshot')
    document = None
    for sequence, _, batch, kind, digest, payload in reversed(chain):
        try:
            content = decode(payload)
            document = content if kind == 'full' else apply_snapshot_delta(document, content)
            if document['state']['batches'] != batch or digest_snapshot(document) != digest:
                raise ValueError('snapshot identity mismatch')
        except (ValueError, TypeError, KeyError, OverflowError) as exc:
            raise InvalidLineage(f'invalid checkpoint content at {sequence}') from exc
    return document, len(chain) - 1
