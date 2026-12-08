from .durability import sync_directory


def prune(directory, ordered, keep):
    removed = ordered[keep:]
    for record in removed:
        record.path.unlink()
    if removed:
        sync_directory(directory)
