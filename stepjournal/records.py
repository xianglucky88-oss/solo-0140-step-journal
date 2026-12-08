from dataclasses import dataclass
from pathlib import Path
import re


NAME = re.compile(r'checkpoint-(0|[1-9][0-9]*)\.json\Z')


@dataclass(frozen=True)
class Record:
    sequence: int
    path: Path


def list_records(directory):
    records = []
    for path in directory.iterdir():
        match = NAME.fullmatch(path.name)
        if match and len(match[1]) <= 19 and path.is_file() and not path.is_symlink():
            records.append(Record(int(match[1]), path))
    return sorted(records, key=lambda record: record.sequence, reverse=True)
