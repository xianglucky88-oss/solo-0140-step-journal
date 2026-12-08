from dataclasses import dataclass


@dataclass(frozen=True)
class SubjectGradient:
    """A subject's summed gradient over every record it contributed to a window."""

    subject: str
    gradient: tuple[float, ...]
