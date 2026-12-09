import argparse
import json
import sys
from collections import deque
from dataclasses import dataclass, replace
from enum import Enum
from time import perf_counter

from skill_router.llm import LLMClient, LLMError
from skill_router.policy import Policy
from skill_router.router import CoverageGap, Router
from skill_router.synthesis import synthesize

type Point = tuple[int, int]

TRAINING_MAP = ("S.~.G", "..=..", "..~..")
HELD_OUT_MAP = ("..=..", "..~..", "G.~.S")
DIRECT_MAP = ("..~..", "S.=.G", "..~..")


class Move(Enum):
    UP = (0, -1)
    DOWN = (0, 1)
    LEFT = (-1, 0)
    RIGHT = (1, 0)


@dataclass(frozen=True)
class Observation:
    tiles: tuple[str, ...]
    position: Point

    def find(self, tile: str) -> Point | None:
        return next(
            ((x, y) for y, row in enumerate(self.tiles) for x, cell in enumerate(row) if cell == tile),
            None,
        )

    def move(self, action: Move) -> "Observation | None":
        dx, dy = action.value
        x, y = self.position[0] + dx, self.position[1] + dy
        if 0 <= y < len(self.tiles) and 0 <= x < len(self.tiles[y]) and self.tiles[y][x] != "~":
            return replace(self, position=(x, y))
        return None


type GridPolicy = Policy[Point, Observation, Move]
type GridGap = CoverageGap[Point, Observation]
type GridRouter = Router[Point, Observation, Move]


def load_map(tiles: tuple[str, ...]) -> tuple[Point, Observation]:
    observation = Observation(tiles, (0, 0))
    start, goal = observation.find("S"), observation.find("G")
    assert start is not None and goal is not None
    return goal, replace(observation, position=start)


def basic_move(goal: Point, observation: Observation) -> Move | None:
    x, y = observation.position
    if x != goal[0]:
        action = Move.RIGHT if x < goal[0] else Move.LEFT
    elif y != goal[1]:
        action = Move.DOWN if y < goal[1] else Move.UP
    else:
        return None
    return action if observation.move(action) is not None else None


def select_first(_goal: Point, _observation: Observation, candidates: tuple[GridPolicy, ...]) -> GridPolicy:
    """Deterministic Jev stand-in."""
    return candidates[0]


def bridge_policy(above: Move, below: Move) -> GridPolicy:
    def applies(goal: Point, observation: Observation) -> bool:
        bridge = observation.find("=")
        x = observation.position[0]
        return bridge is not None and min(x, goal[0]) < bridge[0] < max(x, goal[0])

    def finished(_goal: Point, observation: Observation) -> bool:
        bridge = observation.find("=")
        return bridge is not None and observation.position[1] == bridge[1]

    def step(_goal: Point, observation: Observation) -> Move:
        bridge = observation.find("=")
        assert bridge is not None
        return above if observation.position[1] < bridge[1] else below

    return Policy("reach_bridge_row", applies, finished, step)


def generate_bridge_policy(_gap: GridGap) -> GridPolicy:
    """Deterministic LLM stand-in for the river scenario."""
    return bridge_policy(Move.DOWN, Move.UP)


def generate_with_model(client: LLMClient, gap: GridGap) -> GridPolicy:
    context = {"map": gap.observation.tiles, "position": gap.observation.position, "goal": gap.goal}
    start = perf_counter()
    reply = client.ask_json(
        "The basic action is blocked by a river (~). The bridge (=) is passable. "
        "Coordinates use x to the right and y down from the upper left. "
        "Write a reusable action table to reach the bridge row so basic actions can resume. "
        "Return only a JSON object with keys above and below, each set to one of "
        "UP, DOWN, LEFT, RIGHT. The keys describe where the agent is relative to the bridge row. "
        f"Current context: {json.dumps(context)}"
    )
    try:
        candidate = bridge_policy(Move[reply["above"]], Move[reply["below"]])
    except (KeyError, TypeError):
        raise LLMError("SLOW model returned an invalid bridge action table") from None
    print(f"slow model proposed an action table in {perf_counter() - start:.2f}s")
    return candidate


def select_with_model(
    client: LLMClient, goal: Point, observation: Observation, candidates: tuple[GridPolicy, ...]
) -> GridPolicy | None:
    choices = {
        policy.name: (policy, action.name)
        for policy in candidates
        if observation.move(action := policy.step(goal, observation)) is not None
    }
    if not choices:
        return None
    if (move := basic_move(goal, observation)) is not None:
        choices["basic_action"] = (None, move.name)
    if len(choices) == 1:
        return next(iter(choices.values()))[0]

    context = {
        "map": observation.tiles,
        "position": observation.position,
        "goal": goal,
        "choices": {name: action for name, (_, action) in choices.items()},
    }
    start = perf_counter()
    result = client.choose(
        "Choose one of the given options to reach the goal. "
        "~ is blocked water, = is a passable bridge. "
        "Coordinates use x to the right and y down from the upper left.",
        context,
        {name: f"Move {action} using {name}" for name, (_, action) in choices.items()},
    )
    name = result.choice
    print(f"fast model picked {name} in {perf_counter() - start:.2f}s, confidence={result.confidence}")
    return choices[name][0]


@dataclass(frozen=True)
class Episode:
    reached_goal: bool
    moves: int
    policy_steps: int


def run(router: GridRouter, goal: Point, observation: Observation) -> Episode:
    policy_steps = 0
    for moves in range(sum(map(len, observation.tiles)) + 1):
        if observation.position == goal:
            return Episode(True, moves, policy_steps)
        decision = router.route(goal, observation)
        if decision.action is None:
            return Episode(False, moves, policy_steps)
        next_observation = observation.move(decision.action)
        if next_observation is None:
            return Episode(False, moves, policy_steps)
        observation = next_observation
        policy_steps += decision.policy is not None
    return Episode(False, moves + 1, policy_steps)


def replay(gap: GridGap, candidate: GridPolicy) -> bool:
    router = Router(select_first, basic_move, lambda _gap: None)
    router.register(candidate)
    positive = run(router, gap.goal, gap.observation)
    mirrored = run(router, *load_map(gap.observation.tiles[::-1]))
    negative = run(router, *load_map(DIRECT_MAP))
    return (
        positive.reached_goal
        and positive.policy_steps > 0
        and mirrored.reached_goal
        and mirrored.policy_steps > 0
        and negative == Episode(True, 4, 0)
    )


def demo(fast: LLMClient | None = None, slow: LLMClient | None = None) -> None:
    # ponytail: process the in-memory queue between episodes, add a worker when generation is remote.
    fast_error: LLMError | None = None

    def select(goal: Point, observation: Observation, candidates: tuple[GridPolicy, ...]) -> GridPolicy | None:
        nonlocal fast_error
        if fast is not None and fast_error is None:
            try:
                return select_with_model(fast, goal, observation, candidates)
            except LLMError as error:
                fast_error = error
                print("Fast model failed. Continuing the episode with local selection.", file=sys.stderr)
        return select_first(goal, observation, candidates)

    def generate(gap: GridGap) -> GridPolicy:
        if slow is None:
            return generate_bridge_policy(gap)
        return generate_with_model(slow, gap)

    pending: deque[GridGap] = deque()
    router = Router(select, basic_move, pending.append)
    training = run(router, *load_map(TRAINING_MAP))
    assert training == Episode(False, 1, 0) and len(pending) == 1
    print(f"first encounter: {training.moves} move, waiting, {len(pending)} synthesis request")

    gap = pending.popleft()
    candidate = synthesize(gap, generate, replay)
    if candidate is None:
        raise LLMError("Candidate policy failed replay")
    router.register(candidate)
    print(f"replay passed: registered {candidate.name}")

    baseline_router = Router(select_first, basic_move, lambda _gap: None)
    baseline = run(baseline_router, *load_map(HELD_OUT_MAP))
    assert not baseline.reached_goal
    print(f"held-out map, basic actions only: stopped after {baseline.moves} move")

    held_out = run(router, *load_map(HELD_OUT_MAP))
    assert held_out.reached_goal and held_out.policy_steps > 0 and not pending
    print(
        f"held-out map: reached goal in {held_out.moves} moves, "
        f"{held_out.policy_steps} policy steps, {len(pending)} new requests"
    )

    direct = run(router, *load_map(DIRECT_MAP))
    assert direct == Episode(True, 4, 0) and not pending
    print(f"direct map: reached goal in {direct.moves} moves, {direct.policy_steps} policy steps")
    if fast_error is not None:
        raise fast_error


def main() -> None:
    parser = argparse.ArgumentParser(description="Run SkillRouter's gridworld demo")
    parser.add_argument("--live", action="store_true", help="use the fast and slow model APIs configured in .env")
    parser.add_argument("--threshold", type=float, nargs="+", help="run the gate study at these development thresholds")
    args = parser.parse_args()
    if args.threshold is not None:
        from . import gated_gridworld

        gated_gridworld.run_study(args.threshold, args.live, parser)
        return
    try:
        if args.live:
            demo(LLMClient.from_env("FAST", timeout=10), LLMClient.from_env("SLOW", timeout=45))
        else:
            demo()
    except LLMError as error:
        parser.exit(1, f"{error}\n")


if __name__ == "__main__":
    main()
