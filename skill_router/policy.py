from collections.abc import Callable
from dataclasses import dataclass


@dataclass(frozen=True)
class Policy[Goal, Observation, Action]:
    name: str
    applies: Callable[[Goal, Observation], bool]
    finished: Callable[[Goal, Observation], bool]
    step: Callable[[Goal, Observation], Action]
