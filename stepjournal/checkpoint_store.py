from pathlib import Path
from .atomic import publish
from .directory_lock import locked
from .envelope import pack
from .records import list_records
from .recovery import recover
from .retention import prune


class CheckpointStore:
    def __init__(self, directory, keep=3):
        if type(keep) is not int or keep < 1:
            raise ValueError('keep must be a positive integer')
        self.directory = Path(directory)
        self.directory.mkdir(parents=True, exist_ok=True)
        self.keep = keep

    def save(self, run):
        sequence = run.state.batches
        if sequence >= 10**19:
            raise ValueError('checkpoint sequence is out of range')
        destination = self.directory / f'checkpoint-{sequence}.json'
        document = pack(sequence, run.snapshot())
        with locked(self.directory, writer=True):
            records = list_records(self.directory)
            if records and records[0].sequence >= sequence:
                raise ValueError('checkpoint sequence must increase')
            publish(destination, document)
            prune(self.directory, list_records(self.directory), self.keep)
        return destination

    def load(self, validate=None):
        with locked(self.directory):
            return recover(list_records(self.directory), validate)
