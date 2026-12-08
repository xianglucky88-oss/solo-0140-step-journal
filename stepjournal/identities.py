from dataclasses import asdict
from hashlib import sha256
from .json_codec import encode


def data_identity(dataset):
    rows = [[*[float(x) for x in row.features], float(row.target), row.subject] for row in dataset.samples]
    return sha256(encode(rows)).hexdigest()


def config_identity(config):
    return sha256(encode(asdict(config))).hexdigest()


def privacy_identity(privacy):
    if privacy is None:
        return None
    return sha256(encode(privacy.identity())).hexdigest()
