"""Confidence gate and bounded skill execution, independent of the environment."""

from collections.abc import Callable
from dataclasses import dataclass
from math import isfinite
from typing import Literal

from .llm import ChoiceResult
from .policy import Policy
from .router import CoverageGap

BASIC, GAP = "basic", "gap"
type Choose = Callable[[str, str | dict | list, dict[str, str]], ChoiceResult]
type Status = Literal["done", "precondition_failed", "illegal_action", "stalled", "budget"]


def validate_threshold(threshold: float | None) -> None:
    if threshold is not None and (not isfinite(threshold) or not 0 <= threshold <= 1):
        raise ValueError("threshold must be between 0 and 1")


@dataclass(frozen=True)
class Judgment[Action]:
    instructions: str
    state: dict
    actions: dict[str, Action]
    criteria: dict[str, str]


@dataclass(frozen=True)
class Skill[Goal, Observation, Action]:
    policy: Policy[Goal, Observation, Action]
    description: str
    body: dict
    source: CoverageGap[Goal, Observation]
    history: tuple[CoverageGap[Goal, Observation], ...]
    relevant: Callable[[Goal, Observation], bool]
    judgment: Callable[[Goal, Observation], Judgment[Action] | None] | None = None


@dataclass(frozen=True)
class Route[Goal, Observation, Action]:
    branch: Literal["basic", "skill", "adapt", "synthesize"]
    reason: str
    selection: ChoiceResult
    skill: Skill[Goal, Observation, Action] | None = None


def gate[Goal, Observation, Action](
    selection: ChoiceResult, candidates: dict[str, Skill[Goal, Observation, Action]],
    executable: set[str], basic_available: bool, threshold: float | None,
) -> Route[Goal, Observation, Action]:
    validate_threshold(threshold)
    if selection.choice == BASIC and basic_available:
        return Route("basic", "basic_chosen", selection)
    if selection.choice == GAP:
        return Route("synthesize", "explicit_gap" if candidates or basic_available else "no_candidates", selection)
    skill = candidates.get(selection.choice)
    if skill is None:
        raise ValueError("selection is outside the available options")
    if selection.choice not in executable:
        return Route("adapt", "precondition_failed", selection, skill)
    confidence = selection.confidence
    if threshold is not None and (
        confidence is None or not isfinite(confidence) or not 0 <= confidence <= 1 or confidence < threshold
    ):
        reason = "missing_confidence" if confidence is None else "confidence_below_threshold"
        return Route("adapt", reason, selection, skill)
    return Route("skill", "skill_chosen", selection, skill)


@dataclass(frozen=True)
class Execution[Observation, Action]:
    status: Status
    observation: Observation
    steps: tuple[tuple[Action, Observation], ...]
    judgments: tuple[ChoiceResult, ...]


def execute_skill[Goal, Observation, Action](
    skill: Skill[Goal, Observation, Action], goal: Goal, observation: Observation,
    advance: Callable[[Observation, Action], Observation | None], budget: int,
    choose: Choose | None = None,
) -> Execution[Observation, Action]:
    policy = skill.policy
    steps = []
    judgments = []
    seen = [observation]
    remaining = max(0, budget)
    while True:
        if policy.finished(goal, observation):
            status = "done"
            break
        if not policy.applies(goal, observation):
            status = "precondition_failed"
            break
        if remaining == 0:
            status = "budget"
            break
        question = skill.judgment(goal, observation) if skill.judgment else None
        if question is not None:
            if choose is None or question.actions.keys() != question.criteria.keys():
                raise ValueError("judgment requires a selector and matching action options")
            answer = choose(question.instructions, question.state, question.criteria)
            if answer.choice not in question.actions:
                raise ValueError("judgment is outside the available options")
            judgments.append(answer)
            action = question.actions[answer.choice]
        else:
            action = policy.step(goal, observation)
        updated = advance(observation, action)
        if updated is None:
            status = "illegal_action"
            break
        steps.append((action, updated))
        observation = updated
        remaining -= 1
        if observation in seen and not policy.finished(goal, observation):
            status = "stalled"
            break
        seen.append(observation)
    return Execution(status, observation, tuple(steps), tuple(judgments))
