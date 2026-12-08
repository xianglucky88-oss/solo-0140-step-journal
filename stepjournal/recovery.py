from dataclasses import dataclass
from .envelope import unpack


@dataclass(frozen=True)
class Recovered:
    sequence: int
    snapshot: dict
    skipped: tuple[tuple[int, str], ...]


class UnavailableCheckpoint(ValueError):
    def __init__(self, skipped):
        super().__init__('no valid checkpoint available')
        self.skipped = tuple(skipped)


def recover(records, validate=None):
    rejected = []
    for record in records:
        try:
            snapshot = unpack(record.path.read_bytes(), record.sequence)
            if validate is not None:
                validate(snapshot)
        except (OSError, ValueError, OverflowError, RecursionError) as exc:
            rejected.append((record.sequence, str(exc)))
        else:
            return Recovered(record.sequence, snapshot, tuple(rejected))
    raise UnavailableCheckpoint(rejected)
