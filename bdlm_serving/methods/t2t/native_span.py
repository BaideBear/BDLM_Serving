"""Position gate for optional admissions, applied after the stock decision."""

from .paid_agreement import EvidenceLedger


def inside_native_span(extra, positions, native):
    edge = max((p for p, take in zip(positions, native, strict=True) if take), default=-1)
    return tuple(p for p in extra if p <= edge)


class NativeSpanLedger(EvidenceLedger):
    def observe(self, **rows):
        extra = super().observe(**rows)
        return inside_native_span(extra, rows["positions"], rows["native"])
