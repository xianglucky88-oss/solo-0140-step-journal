from math import isfinite


def integer(record, key, minimum=0):
    value = record[key]
    if type(value) is not int or value < minimum:
        raise ValueError(f'invalid integer: {key}')
    return value


def vector(record, key, dimension):
    value = record[key]
    if not isinstance(value, (list, tuple)) or len(value) != dimension or any(type(x) not in (float, int) or not isfinite(x) for x in value):
        raise ValueError(f'invalid vector: {key}')
    return tuple(value)
