class BatchError(ValueError):
    """A malformed request against a prediction batch."""


class BatchConflict(BatchError):
    """A submission contradicts an earlier claim for the same observation."""

    def __init__(self, message, *, feature_index=-1, reason='commitment_mismatch'):
        super().__init__(message)
        self.feature_index = feature_index
        self.reason = reason


class UnknownBatch(KeyError):
    """The batch id is not stored on this server."""


class UnknownModel(KeyError):
    """The model id is not registered on this server."""
