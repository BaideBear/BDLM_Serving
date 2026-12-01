"""A request-local, one-for-one admission change after the native IBS vote."""
from dataclasses import dataclass, field


@dataclass
class Policy:
    special: frozenset
    previous: dict = field(default_factory=dict)

    def observe(self, first, rows, ids, native):
        """Inputs and result are block-local; reset on every new head."""
        current = dict(zip(rows, ids, strict=True))
        hit = None
        if len(native) == 1:
            winner, = native
            if (first < winner and first in current and winner in self.previous
                    and self.previous[winner] != current[winner]
                    and self.previous.get(first) == current[first]
                    and current[first] not in self.special and current[winner] not in self.special):
                hit = dict(old=winner, new=first, old_id=current[winner], new_id=current[first],
                           old_previous_id=self.previous[winner])
        self.previous = current
        return hit
