"""Assign one frozen online admission policy to each replay in a process."""

import os


INTERLEAVED_POLICIES = frozenset({
    "slo-pd-burst", "slo-pd-adaptive-occupancy", "slo-pd-slot-cohort",
})


def window_plan(count, default, *, extra_policies=()):
    configured = os.environ.get("ONLINE_SLO_WINDOW_PLAN")
    if configured is None:
        return (default,) * count, False
    policies = tuple(configured.split(","))
    if len(policies) != count or not set(policies) <= INTERLEAVED_POLICIES.union(extra_policies):
        raise ValueError("interleaved replay needs one registered policy per trace")
    return policies, True


def window_label(stem, index, policy, interleaved):
    return f"{index:02d}-{policy}-{stem}" if interleaved else stem
