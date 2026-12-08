import struct


def to_half(value):
    """Round a Python float to an IEEE 754 binary16 value, round to nearest even.

    The returned Python float carries the *exact* value of the binary16 result
    (subnormals included), so converting it back to binary32 never changes it.
    A finite value outside the finite binary16 range rounds to infinity instead
    of raising, mirroring IEEE 754 overflow-to-infinity semantics.
    """
    try:
        packed = struct.pack('e', float(value))
    except (OverflowError, ValueError):
        number = float(value)
        if number != number:
            return float('nan')
        return float('inf') if number > 0 else float('-inf')
    return struct.unpack('e', packed)[0]


def round_float32(value):
    """Round a Python float to an IEEE 754 binary32 value, round to nearest even."""
    return struct.unpack('f', struct.pack('f', float(value)))[0]
