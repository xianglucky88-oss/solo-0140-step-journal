from dataclasses import dataclass


TOTAL_WEIGHT = 10000


@dataclass(frozen=True)
class WorkOrder:
    conditions: tuple[str, ...]
    assignment: tuple[int, ...]
    initial: tuple[int, ...]
    lower: tuple[int, ...]
    upper: tuple[int, ...]
    priority: tuple[int, ...]
    budget: int

    def __post_init__(self):
        conditions = tuple(self.conditions)
        if not conditions or any(type(name) is not str or not name for name in conditions):
            raise ValueError('work order requires nonempty condition names')
        if len(set(conditions)) != len(conditions):
            raise ValueError('condition names must be unique')
        object.__setattr__(self, 'conditions', conditions)
        count = len(conditions)
        for field in ('initial', 'lower', 'upper'):
            values = tuple(getattr(self, field))
            if len(values) != count or any(type(value) is not int for value in values):
                raise ValueError(f'invalid {field} weights')
            object.__setattr__(self, field, values)
        if min(self.lower) < 1 or any(lower > upper for lower, upper in zip(self.lower, self.upper, strict=True)):
            raise ValueError('weight bounds must be positive and ordered')
        if sum(self.lower) > TOTAL_WEIGHT or sum(self.upper) < TOTAL_WEIGHT:
            raise ValueError('weight bounds cannot reach the required total')
        if sum(self.initial) != TOTAL_WEIGHT or any(
                not lower <= value <= upper
                for value, lower, upper in zip(self.initial, self.lower, self.upper, strict=True)):
            raise ValueError('initial allocation must be legal and total 10000')
        assignment = tuple(self.assignment)
        if any(type(index) is not int or not 0 <= index < count for index in assignment):
            raise ValueError('invalid sample condition assignment')
        object.__setattr__(self, 'assignment', assignment)
        priority = tuple(self.priority)
        if any(type(index) is not int for index in priority) or sorted(priority) != list(range(count)):
            raise ValueError('priority must be a permutation of the conditions')
        object.__setattr__(self, 'priority', priority)
        if type(self.budget) is not int or self.budget < 0:
            raise ValueError('transfer budget must be a nonnegative integer')
