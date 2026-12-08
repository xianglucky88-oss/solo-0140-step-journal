import json


def encode(value):
    return json.dumps(value, sort_keys=True, separators=(',', ':'), allow_nan=False).encode('ascii')


def reject_constant(value):
    raise ValueError(f'nonfinite JSON constant: {value}')


def decode(document):
    return json.loads(document, parse_constant=reject_constant)
