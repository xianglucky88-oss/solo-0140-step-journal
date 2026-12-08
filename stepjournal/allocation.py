def allocate(previous, risks, order):
    """Pick the legal integer allocation with the largest weighted risk.

    Starts from the previous (or initial) allocation. Absent conditions
    (risk None) keep their latest weight and stay out of the window. The
    transfer budget is charged once by the total weight moved out of
    source conditions. Ties resolve to the smallest total transfer, then
    to higher weight for conditions earlier in the work order priority.
    """
    count = len(order.conditions)
    rank = [0] * count
    for position, condition in enumerate(order.priority):
        rank[condition] = position
    weights = list(previous)
    sinks = sorted((c for c in range(count) if risks[c] is not None and weights[c] < order.upper[c]),
                   key=lambda c: (-risks[c], rank[c]))
    sources = sorted((c for c in range(count) if risks[c] is not None and weights[c] > order.lower[c]),
                     key=lambda c: (risks[c], -rank[c]))
    headroom = {c: order.upper[c] - weights[c] for c in sinks}
    room = {c: weights[c] - order.lower[c] for c in sources}
    remaining = order.budget
    sink = source = 0
    while sink < len(sinks) and source < len(sources) and remaining:
        high, low = sinks[sink], sources[source]
        if not risks[high] > risks[low]:
            break
        moved = min(headroom[high], room[low], remaining)
        weights[high] += moved
        weights[low] -= moved
        headroom[high] -= moved
        room[low] -= moved
        remaining -= moved
        if not headroom[high]:
            sink += 1
        if not room[low]:
            source += 1
    return tuple(weights)
