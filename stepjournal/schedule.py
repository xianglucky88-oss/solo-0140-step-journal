from dataclasses import replace
from .sample_order import fresh_order


def take_batch(order, size, generator):
    if order.offset == len(order.indices):
        order = fresh_order(len(order.indices), generator, order.epoch + 1)
    end = min(order.offset + size, len(order.indices))
    return order.indices[order.offset:end], replace(order, offset=end)
