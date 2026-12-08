from .data import Dataset, Sample


def regression_data():
    coordinates = ((-1, 1), (0, 1), (1, 0), (2, -1), (0, -1), (-2, 0), (1, 1))
    return Dataset(tuple(Sample((x, y), 2 * x - 0.4 * y + 0.5) for x, y in coordinates))
