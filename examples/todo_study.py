"""Reproduce the Gridworld and local workflow experiments in docs/research."""

import argparse
import json
import math
import platform
import re
from dataclasses import asdict, replace
from itertools import product
from time import perf_counter_ns

from examples import gridworld as grid
from skill_router.llm import LLMClient, LLMError


BYPASS = ("..=..", "S...G", "..~..")
FORK = ("..~..", "S.~.G", "..=..")
GAP = (".....", "S.~.G", "..~..")
WIDE = ("S..~..G", "...~...", "...=...", "...~...")
NEW_LAYOUT = ("....=....", "....~....", "G...~...S", "....~....")
BRIDGE, DETOUR, BASIC, REPORT_GAP = "reach_bridge_row", "river_detour", "basic", "gap"
DESCRIPTIONS = {
    BRIDGE: "reach the bridge row before crossing",
    DETOUR: "detour around the blocked river",
    BASIC: "walk directly toward the goal",
    REPORT_GAP: "report a gap when no option can advance",
}


def basic_router():
    return grid.Router(grid.select_first, grid.basic_move, lambda _gap: None)


def trace_episode(router, goal, observation):
    trace = []
    route_ns = 0
    for _ in range(sum(map(len, observation.tiles)) + 1):
        if observation.position == goal:
            return "goal", trace, route_ns
        start = perf_counter_ns()
        decision = router.route(goal, observation)
        route_ns += perf_counter_ns() - start
        trace.append({
            "position": observation.position, "policy": decision.policy,
            "action": decision.action.name if decision.action is not None else None,
        })
        if decision.action is None:
            return "no_action", trace, route_ns
        next_observation = observation.move(decision.action)
        if next_observation is None:
            return "illegal_action", trace, route_ns
        observation = next_observation
    return "budget", trace, route_ns


def replay_study():
    goal, observation = grid.load_map(grid.TRAINING_MAP)
    observation = observation.move(grid.Move.RIGHT)
    assert observation is not None
    gap = grid.CoverageGap(goal, observation)
    last_row = len(observation.tiles) - 1
    mirrored_goal = (goal[0], last_row - goal[1])
    mirrored_position = (observation.position[0], last_row - observation.position[1])
    negatives = [("direct", *grid.load_map(grid.DIRECT_MAP)), ("bypass", *grid.load_map(BYPASS))]
    positives = [
        ("gap", goal, observation),
        ("mirrored_gap", mirrored_goal, grid.Observation(observation.tiles[::-1], mirrored_position)),
        ("wider_river", *grid.load_map(WIDE)),
    ]
    holdouts = [("held_out", *grid.load_map(grid.HELD_OUT_MAP)), ("new_layout", *grid.load_map(NEW_LAYOUT))]
    basic = basic_router()
    assert all(grid.run(basic, goal, obs).reached_goal for _, goal, obs in negatives)
    assert all(not grid.run(basic, goal, obs).reached_goal for _, goal, obs in positives + holdouts)
    rows = []
    for above, below in product(grid.Move, repeat=2):
        for guarded in (False, True):
            candidate = grid.bridge_policy(above, below)
            if guarded:
                applies = candidate.applies
                candidate = replace(
                    candidate,
                    applies=lambda goal, obs: applies(goal, obs) and not grid.run(basic, goal, obs).reached_goal,
                )
            start = perf_counter_ns()
            legacy = grid.replay(gap, candidate)
            legacy_ns = perf_counter_ns() - start
            router = basic_router()
            router.register(candidate)

            def check(cases, expect_policy):
                results = []
                for label, goal, obs in cases:
                    episode = grid.run(router, goal, obs)
                    passed = episode.reached_goal and (episode.policy_steps > 0) == expect_policy
                    results.append({"case": label, "episode": asdict(episode), "passed": passed})
                return results

            start = perf_counter_ns()
            checks = check(positives, True) + check(negatives, False)
            extended_ns = perf_counter_ns() - start
            admitted = all(case["passed"] for case in checks)
            rows.append({
                "above": above.name, "below": below.name, "guarded": guarded,
                "legacy": legacy, "legacy_ns": legacy_ns, "extended": admitted, "extended_ns": extended_ns,
                "checks": checks, "holdouts": check(holdouts, True) if admitted else [],
            })
    unguarded = next(row for row in rows if row["legacy"] and not row["guarded"])
    guarded = [row for row in rows if row["extended"]]
    assert not unguarded["extended"] and len(guarded) == 1 and guarded[0]["guarded"]
    assert all(case["passed"] for case in guarded[0]["holdouts"])
    failures = [item for item in unguarded["checks"] if not item["passed"]]
    assert [item["case"] for item in failures] == ["bypass"]
    router = basic_router()
    router.register(grid.bridge_policy(grid.Move.DOWN, grid.Move.UP))
    status, trace, _ = trace_episode(router, *grid.load_map(BYPASS))
    return {"candidates": rows, "bypass_regression": {"status": status, "trace": trace}}


def contract_probes():
    goal, observation = grid.load_map(FORK)
    observation = observation.move(grid.Move.RIGHT)
    assert observation is not None
    bridge = grid.bridge_policy(grid.Move.DOWN, grid.Move.UP)
    reports = []
    probes = [
        ("no_candidate", grid.select_first, None),
        ("candidate_declined", lambda *_: None, bridge),
        ("invalid_selected_action", grid.select_first, replace(bridge, step=lambda *_: grid.Move.RIGHT)),
        ("no_progress_loop", grid.select_first, replace(
            bridge, finished=lambda *_: False,
            step=lambda _, obs: grid.Move.UP if obs.position[1] else grid.Move.DOWN,
        )),
    ]
    for name, select, candidate in probes:
        gaps = []
        router = grid.Router(select, grid.basic_move, gaps.append)
        if candidate is not None:
            router.register(candidate)
        status, trace, route_ns = trace_episode(router, goal, observation)
        reports.append({"case": name, "status": status, "trace": trace, "gaps": len(gaps), "route_ns": route_ns})
    assert [(row["status"], row["gaps"]) for row in reports] == [
        ("no_action", 1), ("no_action", 1), ("illegal_action", 0), ("budget", 0),
    ]
    return reports


def choice_details(result):
    return {
        "confidence": result.confidence,
        "probabilities": result.probabilities,
        "usage": result.usage,
        "model": result.model if result.model and re.fullmatch(r"jev-[\w.-]+", result.model) else None,
    }


def similarity(task, description):
    query = set(re.findall("[a-z]+", task.lower()))
    terms = set(re.findall("[a-z]+", description.lower()))
    return len(query & terms) / math.sqrt(len(query) * len(terms))


def execute_choice(goal, observation, decision, policies):
    """Execute the first choice, then continue locally within the shared budget."""
    active = policies.get(decision.policy)
    action = decision.action
    trace = []
    for _ in range(sum(map(len, observation.tiles)) + 1):
        if observation.position == goal:
            return "goal", trace
        trace.append({"position": observation.position, "action": action.name if action is not None else None,
                      "policy": active.name if active is not None else None})
        if action is None:
            return "no_action", trace
        next_observation = observation.move(action)
        if next_observation is None:
            return "illegal_action", trace
        observation = next_observation
        if active is not None and (active.finished(goal, observation) or not active.applies(goal, observation)):
            active = None
        action = active.step(goal, observation) if active is not None else grid.basic_move(goal, observation)
    return "budget", trace


def routing_study(*clients, skill_descriptions=None):
    model_clients = {
        "jev" if client.is_system_one else "generic_llm" + (
            f"_{client.reasoning_effort}" if client.reasoning_effort else ""
        ): client for client in clients
    }
    bridge = grid.bridge_policy(grid.Move.DOWN, grid.Move.UP)
    detour = grid.Policy(
        DETOUR, bridge.applies, lambda goal, obs: obs.position[1] != goal[1],
        lambda goal, obs: grid.Move.UP if bridge.step(goal, obs) == grid.Move.DOWN else grid.Move.DOWN,
    )
    policies = {policy.name: policy for policy in (bridge, detour)}
    fixtures = [
        (f"fork_{x}_{y}", tuple(row[::x] for row in FORK[::y]), BRIDGE)
        for x, y in product((1, -1), repeat=2)
    ] + [("direct", grid.DIRECT_MAP, BASIC), ("bypass", BYPASS, BASIC),
         ("gap_north", GAP, REPORT_GAP), ("gap_south", GAP[::-1], REPORT_GAP)]
    results = []
    for label, tiles, expected in fixtures:
        goal, observation = grid.load_map(tiles)
        if expected != BASIC:
            observation = observation.move(grid.basic_move(goal, observation))
            assert observation is not None and grid.basic_move(goal, observation) is None
        if expected == REPORT_GAP:
            vertical = grid.Move.UP if label == "gap_north" else grid.Move.DOWN
            observation_end = observation
            for action in (vertical, grid.Move.RIGHT, grid.Move.RIGHT, grid.Move.RIGHT,
                           grid.Move.DOWN if vertical == grid.Move.UP else grid.Move.UP):
                observation_end = observation_end.move(action)
                assert observation_end is not None
            assert observation_end.position == goal
        task = "Walk directly to the goal." if expected == BASIC else "Detour around the blocked river and reach the goal."
        for method in ["jev_proxy", "description_similarity", *model_clients]:
            descriptions = skill_descriptions if skill_descriptions is not None and method in model_clients else DESCRIPTIONS
            gaps = []
            offered = {}
            calls = 0
            model_ns = 0
            model_result = None

            def select(goal, obs, candidates):
                nonlocal calls, model_ns, model_result
                valid = {}
                for policy in candidates:
                    action = policy.step(goal, obs)
                    if obs.move(action) is not None:
                        valid[policy.name] = policy, action.name
                if (action := grid.basic_move(goal, obs)) is not None:
                    valid[BASIC] = None, action.name
                else:
                    valid[REPORT_GAP] = None, None
                offered.update({name: [direction, descriptions[name]] for name, (_, direction) in valid.items()})
                if method == "jev_proxy":
                    if BASIC in valid:
                        return None
                    bridge_position = obs.find("=")
                    return valid.get(BRIDGE, (None, None))[0] if bridge_position is not None else None
                if method == "description_similarity":
                    return valid[max(valid, key=lambda name: similarity(task, DESCRIPTIONS[name]))][0]
                calls += 1
                start = perf_counter_ns()
                try:
                    result = model_clients[method].choose(
                        "Choose a Gridworld option for reaching G. ~ is impassable; = is a bridge. "
                        "Rows run top to bottom, positions are [column, row]. If two actions are possible, "
                        "consider the map. A selected skill runs to completion before basic movement resumes.",
                        {"task": task, "tiles": tiles, "position": obs.position, "goal": goal, "options": offered},
                        {name: descriptions[name] for name in valid},
                    )
                    model_result = choice_details(result)
                finally:
                    model_ns += perf_counter_ns() - start
                return valid[result.choice][0]

            router = grid.Router(select, grid.basic_move, gaps.append)
            for policy in policies.values():
                router.register(policy)
            row = {"case": label, "method": method, "expected": expected, "tiles": tiles,
                   "start": observation.position, "goal": goal}
            start = perf_counter_ns()
            try:
                decision = router.route(goal, observation)
            except LLMError as error:
                row.update(status="model_error", error=str(error), route_ns=perf_counter_ns() - start)
            else:
                row["route_ns"] = perf_counter_ns() - start
                status, trace = execute_choice(goal, observation, decision, policies)
                choice = decision.policy or (REPORT_GAP if gaps else BASIC)
                row.update(status=status, choice=choice, correct=choice == expected, gaps=len(gaps), trace=trace)
            row.update(end_to_end_ns=perf_counter_ns() - start, model_calls=calls, model_ns=model_ns, offered=offered)
            if model_result is not None:
                row["model_result"] = model_result
            results.append(row)
    local = [row for row in results if row["method"] in ("jev_proxy", "description_similarity")]
    assert len(local) == 16 and all(
        row["correct"] == (row["method"] == "jev_proxy" or row["expected"] != BRIDGE) for row in local
    )
    return results


RECORDS = {
    "vpn": ("Virtual Private Network", "Network Operations"),
    "pwd": ("Password Reset", "Identity Operations"),
    "disk": ("Disk Encryption", "Endpoint Security"),
    "mail": ("Email Distribution List", "Messaging Operations"),
}
REQUESTS = [
    ("control", "Virtual Private Network", "vpn"),
    ("control", "Password Reset", "pwd"),
    ("held_out", "access the internal network from home", "vpn"),
    ("held_out", "I forgot the password for signing in", "pwd"),
    ("held_out", "protect the files if my laptop is stolen", "disk"),
    ("held_out", "send to the entire team using one email address", "mail"),
]


def workflow_study(*clients):
    model_clients = {"hybrid_jev" if client.is_system_one else "hybrid_llm": client for client in clients}
    rows = []
    options = {key: label for key, (label, _) in RECORDS.items()}
    for split, request, expected in REQUESTS:
        for method in ["exact_label", "hybrid_oracle", *model_clients]:
            start = perf_counter_ns()
            trace = ["open_list", "read_labels"]
            chosen = next((key for key, label in options.items() if request.casefold() == label.casefold()), None)
            decision, error, model_ns = "exact_match", None, 0
            model_result = None
            if chosen is None:
                decision = method
                if method == "hybrid_oracle":
                    chosen = expected
                if method in model_clients:
                    judge_start = perf_counter_ns()
                    try:
                        result = model_clients[method].choose(
                            "Select the record that best matches the service request.",
                            {"request": request, "records": options}, options,
                        )
                        chosen = result.choice
                        model_result = choice_details(result)
                    except LLMError as exc:
                        error = str(exc)
                    model_ns = perf_counter_ns() - judge_start
            answer = None
            if chosen is not None:
                trace.extend(("open_form", "read_owner", "answer"))
                answer = RECORDS[chosen][1]
            rows.append({"split": split, "request": request, "method": method, "decision": decision,
                         "expected": expected, "record": chosen, "answer": answer, "trace": trace,
                         "success": chosen == expected and answer == RECORDS[expected][1], "error": error,
                         "model_calls": int(decision in model_clients), "model_ns": model_ns,
                         "end_to_end_ns": perf_counter_ns() - start})
            if model_result is not None:
                rows[-1]["model_result"] = model_result
    assert all(row["success"] == (row["split"] == "control" or row["method"] == "hybrid_oracle")
               for row in rows if row["method"] in ("exact_label", "hybrid_oracle"))
    return rows


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", choices=("FAST", "SLOW", "BOTH"), help="include real trials from one or both configured tiers")
    args = parser.parse_args()
    try:
        tiers = ("FAST", "SLOW") if args.model == "BOTH" else (args.model,) if args.model else ()
        clients = [LLMClient.from_env(tier, timeout=15) for tier in tiers]
    except LLMError as error:
        parser.exit(1, f"{error}\n")
    report = {"python": platform.python_version(), "model_tier": args.model,
              "replay": replay_study(), "contract": contract_probes(),
              "routing": routing_study(*clients), "workflow": workflow_study(*clients)}
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
