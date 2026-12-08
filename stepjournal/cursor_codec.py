from .sample_order import SampleOrder
from .wire_fields import integer


def decode_cursor(data, size, batch_size, batches):
    epoch = integer(data, 'epoch')
    offset = integer(data, 'offset')
    indices = data['indices']
    if not isinstance(indices, (list, tuple)) or len(indices) != size or any(type(x) is not int for x in indices) or set(indices) != set(range(size)):
        raise ValueError('checkpoint cursor does not contain a permutation')
    expected_batches = epoch * ((size + batch_size - 1) // batch_size) + (offset + batch_size - 1) // batch_size
    if offset > size or (offset != size and offset % batch_size) or expected_batches != batches or (epoch and offset == 0):
        raise ValueError('checkpoint progress and cursor disagree')
    return SampleOrder(epoch, offset, tuple(indices))
