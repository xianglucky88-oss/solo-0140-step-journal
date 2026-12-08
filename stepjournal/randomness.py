from random import Random


def restore_random(record):
    if not isinstance(record, (list, tuple)) or len(record) != 3 or not isinstance(record[1], (list, tuple)):
        raise ValueError('invalid random state')
    version, sequence, gaussian = record
    if type(version) is not int or version != 3 or len(sequence) != 625 or gaussian is not None:
        raise ValueError('unsupported random state')
    if any(type(x) is not int or not 0 <= x < 2**32 for x in sequence[:-1]):
        raise ValueError('invalid random state words')
    if type(sequence[-1]) is not int or not 0 <= sequence[-1] <= 624:
        raise ValueError('invalid random state position')
    generator = Random(0)
    generator.setstate((version, tuple(sequence), None))
    return generator
