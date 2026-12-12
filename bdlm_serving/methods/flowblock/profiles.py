"""Shared default settings from the pinned FlowBlock public entry point."""

from dataclasses import dataclass

WINDOW = 2
SPAWN_THRESHOLD = .6
DECODE_THRESHOLD = .5


@dataclass(frozen=True)
class Profile:
    spawn: float
    confidence: float
    edit: float
    post_edit: int


def profile_for(model):
    """Apply one FlowBlock operating point across every workload."""
    if model == "llada":
        return Profile(SPAWN_THRESHOLD, DECODE_THRESHOLD, .0, 16)
    if model == "sdar":
        # SDAR's model bridge has no T2T capability.
        return Profile(SPAWN_THRESHOLD, DECODE_THRESHOLD, 2., 0)
    raise ValueError(f"unsupported FlowBlock model: {model}")
