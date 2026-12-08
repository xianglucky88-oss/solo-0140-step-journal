from contextlib import contextmanager
from fcntl import flock, LOCK_EX, LOCK_SH


@contextmanager
def locked(directory, writer=False):
    with (directory / '.checkpoint.lock').open('a+b') as handle:
        flock(handle.fileno(), LOCK_EX if writer else LOCK_SH)
        yield
