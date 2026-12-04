"""A bounded prefix-length correction for a calibrated closing TimeDB."""
from bisect import bisect_left
from math import isfinite


def interpolate(points, axis, x):
    """Linear interpolation restricted to the measured interval."""
    i = bisect_left(axis, x)
    if i < len(axis) and axis[i] == x:
        return points[x]
    if 0 < i < len(axis):
        lo, hi = axis[i-1:i+1]
        return points[lo]+(points[hi]-points[lo])*(x-lo)/(hi-lo)
    return None


class ClosingPrefixCost:
    def __init__(self, data, *, timedb_sha256):
        if data["timedb_sha256"] != timedb_sha256 or data["feature"] != "sum_committed_prefix_rows":
            raise ValueError("closing-prefix model has a different TimeDB or feature contract")
        self.n = data["n"]
        self.coefficient = data["coefficient_ms_per_row"]
        self.lo, self.hi = data["trained_prefix_bounds"]
        self.anchors = {int(r["S"]): r["prefix_rows"] for r in data["anchors"]}
        if (not isfinite(self.coefficient) or not self.anchors or not 0 <= self.lo <= self.hi
                or any(not self.lo <= value <= self.hi for value in self.anchors.values())):
            raise ValueError("invalid closing-prefix calibration")
        self.axis = sorted(self.anchors)

    def correction(self, n, total, prefix_rows):
        if n != self.n:
            return None
        reference = interpolate(self.anchors, self.axis, total)
        if reference is None:
            return None
        bounded = min(max(prefix_rows, self.lo), self.hi)
        return self.coefficient*(bounded-reference), bounded != prefix_rows
