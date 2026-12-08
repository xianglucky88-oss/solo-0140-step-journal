import os
from pathlib import Path
from tempfile import NamedTemporaryFile
from .durability import sync_directory


def publish(destination, document):
    temporary = None
    try:
        with NamedTemporaryFile(dir=destination.parent, prefix='.pending-', delete=False) as handle:
            temporary = Path(handle.name)
            handle.write(document)
            handle.flush()
            os.fsync(handle.fileno())
        os.link(temporary, destination)
        sync_directory(destination.parent)
    finally:
        if temporary is not None:
            temporary.unlink(missing_ok=True)
