from .data import Dataset, Sample
from .work_order import WorkOrder


def regression_data():
    coordinates = ((-1, 1), (0, 1), (1, 0), (2, -1), (0, -1), (-2, 0), (1, 1))
    return Dataset(tuple(Sample((x, y), 2 * x - 0.4 * y + 0.5) for x, y in coordinates))


def load_profile_data():
    profile = (
        ('nominal', (-2.0, 0.5)), ('nominal', (-1.0, 1.0)), ('nominal', (0.0, 1.5)),
        ('nominal', (1.0, 0.0)), ('nominal', (2.0, -0.5)), ('nominal', (0.5, -1.0)),
        ('surge', (3.0, 1.0)), ('surge', (3.5, 0.5)), ('surge', (4.0, 1.5)),
        ('transient', (-3.0, -1.0)),
    )
    offsets = {'nominal': 0.0, 'surge': 6.0, 'transient': -4.0}
    samples = tuple(Sample((x, y), 1.5 * x - 0.5 * y + 0.25 + offsets[condition]) for condition, (x, y) in profile)
    conditions = ('nominal', 'surge', 'transient')
    index = {name: position for position, name in enumerate(conditions)}
    order = WorkOrder(conditions=conditions,
                      assignment=tuple(index[condition] for condition, _ in profile),
                      initial=(7000, 2000, 1000), lower=(1000, 1000, 500),
                      upper=(8000, 6000, 3000), priority=(1, 2, 0), budget=1200)
    return Dataset(samples), order
