from collections.abc import Callable

from .policy import Policy
from .router import CoverageGap


def synthesize[Goal, Observation, Action](
    gap: CoverageGap[Goal, Observation],
    generate: Callable[[CoverageGap[Goal, Observation]], Policy[Goal, Observation, Action]],
    replay: Callable[[CoverageGap[Goal, Observation], Policy[Goal, Observation, Action]], bool],
) -> Policy[Goal, Observation, Action] | None:
    """Generate and replay a candidate outside the routing loop."""
    candidate = generate(gap)
    return candidate if replay(gap, candidate) else None
