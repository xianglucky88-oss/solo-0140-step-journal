"""Stable identities for sparse datasets and configurations.

Sparse mode must hash finite values deterministically without building a dense
vector of the declared dimension.  The data identity is a SHA-256 over a
canonical JSON document listing only nonzero coordinates, so equal logical
data hashes equally and the declared dimension participates explicitly.
"""

from hashlib import sha256

from .json_codec import encode


def sparse_data_identity(dataset):
    rows = []
    for sample in dataset.samples:
        rows.append([[[index, float(value)] for index, value in sample.features], float(sample.target)])
    return sha256(encode({'dimension': dataset.dimension, 'rows': rows})).hexdigest()


def sparse_config_identity(config):
    return sha256(encode(config.identity_record())).hexdigest()
