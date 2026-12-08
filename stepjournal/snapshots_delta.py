from copy import deepcopy
from hashlib import sha256

from .json_codec import encode


def digest_snapshot(snapshot):
    return sha256(encode(snapshot)).hexdigest()


def _compare(before, after, path, changes):
    if type(before) is dict and type(after) is dict and before.keys() == after.keys():
        for key in sorted(before):
            _compare(before[key], after[key], (*path, key), changes)
    elif type(before) is list and type(after) is list and len(before) == len(after):
        for index, (old, new) in enumerate(zip(before, after, strict=True)):
            _compare(old, new, (*path, index), changes)
    elif before != after or type(before) is not type(after) or type(before) is float and encode(before) != encode(after):
        changes.append([list(path), after])


def snapshot_delta(before, after):
    changes = []
    _compare(before, after, (), changes)
    return changes


def apply_snapshot_delta(base, changes):
    if not isinstance(changes, list):
        raise ValueError('checkpoint delta must be a list')
    current = deepcopy(base)
    try:
        for path, value in changes:
            if not isinstance(path, list) or not path:
                raise ValueError('checkpoint delta requires a nonempty path')
            target = current
            for key in path[:-1]:
                target = _checked_child(target, key)
            _checked_child(target, path[-1])
            target[path[-1]] = value
    except (IndexError, KeyError, TypeError) as exc:
        raise ValueError('checkpoint delta references a missing value') from exc
    return current


def _checked_child(parent, key):
    if isinstance(parent, dict) and isinstance(key, str):
        return parent[key]
    if isinstance(parent, list) and type(key) is int and key >= 0:
        return parent[key]
    raise ValueError('checkpoint delta key does not match its container')
