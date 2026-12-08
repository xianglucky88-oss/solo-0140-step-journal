from .data import Dataset, Sample


def regression_data():
    coordinates = ((-1, 1), (0, 1), (1, 0), (2, -1), (0, -1), (-2, 0), (1, 1))
    return Dataset(tuple(Sample((x, y), 2 * x - 0.4 * y + 0.5) for x, y in coordinates))


def private_regression_data():
    """Ten labeled records across four subjects; the final micro-batch is short."""

    coordinates = (
        (-1, 1, 's1'), (0, 1, 's1'), (1, 0, 's2'), (2, -1, 's2'), (0, -1, 's3'),
        (-2, 0, 's3'), (1, 1, 's4'), (-1, -1, 's1'), (1, -1, 's2'), (0, 2, 's4'),
    )
    return Dataset(tuple(Sample((x, y), 2 * x - 0.4 * y + 0.5, subject) for x, y, subject in coordinates))
