from collections.abc import Callable
from dataclasses import dataclass

from .policy import Policy


@dataclass(frozen=True)
class CoverageGap[Goal, Observation]:
    goal: Goal
    observation: Observation


@dataclass(frozen=True)
class Decision[Action]:
    action: Action | None
    policy: str | None = None


class Router[Goal, Observation, Action]:
    def __init__(
        self,
        select: Callable[
            [Goal, Observation, tuple[Policy[Goal, Observation, Action], ...]],
            Policy[Goal, Observation, Action] | None,
        ],
        basic_action: Callable[[Goal, Observation], Action | None],
        report_gap: Callable[[CoverageGap[Goal, Observation]], None],
    ):
        self.select = select
        self.basic_action = basic_action
        self.report_gap = report_gap
        self.policies: dict[str, Policy[Goal, Observation, Action]] = {}

    def register(self, policy: Policy[Goal, Observation, Action]) -> None:
        self.policies[policy.name] = policy

    def route(self, goal: Goal, observation: Observation) -> Decision[Action]:
        candidates = tuple(
            policy
            for policy in self.policies.values()
            if policy.applies(goal, observation) and not policy.finished(goal, observation)
        )
        if candidates:
            selected = self.select(goal, observation, candidates)
            if selected is not None and any(selected is policy for policy in candidates):
                return Decision(selected.step(goal, observation), selected.name)

        action = self.basic_action(goal, observation)
        if action is None:
            self.report_gap(CoverageGap(goal, observation))
        return Decision(action)
