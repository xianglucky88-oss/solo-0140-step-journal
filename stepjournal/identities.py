from dataclasses import asdict
from hashlib import sha256
from .json_codec import encode


def data_identity(dataset):
    rows = [[*[float(x) for x in row.features], float(row.target)] for row in dataset.samples]
    return sha256(encode(rows)).hexdigest()


def config_identity(config):
    return sha256(encode(asdict(config))).hexdigest()


def work_order_identity(order):
    return sha256(encode(asdict(order))).hexdigest()
