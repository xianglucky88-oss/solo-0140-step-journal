import hashlib
from math import isfinite

from ..json_codec import encode


def canonical_number(value):
    """Normalize a wire number to a deterministic finite float."""
    if isinstance(value, bool) or type(value) not in (int, float):
        raise ValueError('feature value must be a finite number')
    number = float(value)
    if not isfinite(number):
        raise ValueError('feature value must be finite')
    if number == 0.0:
        number = 0.0  # collapse -0.0 and 0 onto one representation
    return number


def commitment(batch_id, index, value):
    """Hash a single feature measurement without exposing the raw value.

    The digest binds the batch id, the feature index and the canonicalized
    value, so the coordinator can compare claims from different endpoints
    while the raw feature remains on the collector.
    """
    if type(batch_id) is not str or not batch_id:
        raise ValueError('commitment requires a batch id')
    if type(index) is not int or index < 0:
        raise ValueError('feature index must be a nonnegative integer')
    number = canonical_number(value)
    payload = encode({'b': batch_id, 'i': index, 'v': repr(number)})
    return hashlib.sha256(payload).hexdigest()
