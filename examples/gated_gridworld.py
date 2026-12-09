"""Gridworld skill adaptation and replay with a configurable Jev gate."""

import argparse
import json
import re
from concurrent.futures import ThreadPoolExecutor
from dataclasses import asdict, replace
from functools import partial
from time import perf_counter

from skill_router.gated import BASIC, GAP, Skill, execute_skill, gate, validate_threshold
from skill_router.llm import ChoiceResult, LLMClient, LLMError
from skill_router.policy import Policy
from skill_router.router import CoverageGap

from . import gridworld as grid

NAME = "cross_river"
DETOUR = "move_along_bank"
DEFAULT_THRESHOLDS = (0, 0.25, 0.5, 0.75, 1)


def scenario(distance, *, width=7, wall=3, below=False, reverse=False, marker="="):
    rows = ["." * wall + "~" + "." * (width - wall - 1)] * (distance + 2)
    start_row, crossing_row = (distance, 0) if below else (0, distance)
    start, goal = (wall + 1, 0) if reverse else (wall - 1, width - 1)
    row = list(rows[start_row])
    row[start], row[goal] = "S", "G"
    rows[start_row] = "".join(row)
    rows[crossing_row] = rows[crossing_row].replace("~", marker)
    return CoverageGap(*grid.load_map(tuple(rows)))


def walk_basic(goal, obs, budget):
    trace = []
    for _ in range(budget):
        if obs.position == goal or (action := grid.basic_move(goal, obs)) is None:
            break
        obs = obs.move(action)
        trace.append((action, obs))
    return obs, trace


def make_skill(body, source, history=()):
    try:
        marker = {"bridge": "=", "opening": "O"}[body["crossing"]]
        above, below = grid.Move[body["above"]], grid.Move[body["below"]]
        distance = body["max_row_distance"]
        if type(distance) is not int or not 1 <= distance <= 8:
            raise ValueError
    except (KeyError, TypeError, ValueError):
        raise LLMError("candidate has an invalid crossing, direction or row distance") from None

    def relevant(goal, obs):
        for tile in ("=", "O"):
            point = obs.find(tile)
            if point and min(obs.position[0], goal[0]) < point[0] < max(obs.position[0], goal[0]):
                return True
        return False

    def applies(goal, obs):
        point = obs.find(marker)
        if not point or not min(obs.position[0], goal[0]) < point[0] < max(obs.position[0], goal[0]):
            return False
        if abs(point[1] - obs.position[1]) > distance:
            return False
        final, _ = walk_basic(goal, obs, sum(map(len, obs.tiles)))
        return final.position != goal

    def finished(_goal, obs):
        point = obs.find(marker)
        return point is not None and point[1] == obs.position[1]

    def step(_goal, obs):
        return above if obs.position[1] < obs.find(marker)[1] else below

    return Skill(
        Policy(NAME if marker == "=" else "cross_opening", applies, finished, step),
        f"Align vertically with crossing marker {marker} within {distance} rows, then resume basic movement.",
        {"crossing": body["crossing"], "max_row_distance": distance, "above": above.name, "below": below.name},
        source, history or (source,), relevant,
    )


def starter():
    return make_skill(
        {"crossing": "bridge", "max_row_distance": 1, "above": "DOWN", "below": "UP"},
        scenario(1),
    )


def distractor():
    skill = make_skill(
        {"crossing": "bridge", "max_row_distance": 2, "above": "DOWN", "below": "DOWN"},
        scenario(1),
    )
    return replace(
        skill, policy=replace(skill.policy, name=DETOUR),
        description="Follow the bank down for up to two rows until aligned with a bridge, then resume basic movement.",
    )


def trace_steps(steps):
    return [[action.name, obs.position] for action, obs in steps]


def execute_case(case, skill=None):
    goal, obs = case.goal, case.observation
    budget = sum(map(len, obs.tiles))
    trace = []
    status = "basic"
    if skill is not None:
        run = execute_skill(skill, goal, obs, grid.Observation.move, budget)
        obs, status = run.observation, run.status
        trace = trace_steps(run.steps)
        if status != "done":
            return {"success": False, "status": status, "position": obs.position, "skill_steps": trace}
    obs, basic = walk_basic(goal, obs, budget - len(trace))
    return {
        "success": obs.position == goal, "status": status, "position": obs.position,
        "skill_steps": trace, "basic_steps": trace_steps(basic),
    }


def replay(candidate, current, original=None):
    obs = current.observation
    mirrored = CoverageGap(
        (len(obs.tiles[0]) - 1 - current.goal[0], current.goal[1]),
        grid.Observation(tuple(row[::-1] for row in obs.tiles), (len(obs.tiles[0]) - 1 - obs.position[0], obs.position[1])),
    )
    marker = "=" if candidate.body["crossing"] == "bridge" else "O"
    bypass = CoverageGap(*grid.load_map((f"..{marker}....", "S.....G", "...~...")))
    tests = [("current", current, True), ("variant", mirrored, True), ("negative", bypass, False)]
    if original is not None:
        tests.extend((f"history_{index}", case, True) for index, case in enumerate(original.history))
    records = []
    for label, case, expect_skill in tests:
        active = candidate if expect_skill or candidate.policy.applies(case.goal, case.observation) else None
        result = execute_case(case, active)
        passed = result["success"] and bool(result["skill_steps"]) == expect_skill
        records.append({"case": label, "passed": passed, "input": asdict(case), **result})
    return records


def options_for(case, library):
    goal, obs = case.goal, case.observation
    candidates = {skill.policy.name: skill for skill in library if skill.relevant(goal, obs)}
    criteria = {GAP: "No existing skill or basic action can solve this task. Request a new skill."}
    executable = set()
    for name, skill in candidates.items():
        valid = skill.policy.applies(goal, obs) and not skill.policy.finished(goal, obs)
        marker = "=" if skill.body["crossing"] == "bridge" else "O"
        if obs.find(marker) is None:
            availability = "This skill's crossing marker is absent. Adapting this skill cannot change its crossing type."
        else:
            availability = "Ready to execute." if valid else "Needs a change before execution."
        criteria[name] = f"{skill.description} {availability}"
        if valid:
            executable.add(name)
    basic_available = grid.basic_move(goal, obs) is not None
    if basic_available:
        criteria[BASIC] = "Take the legal direct step toward the goal and continue with basic movement."
    return candidates, criteria, executable, basic_available


def choose_route(case, library, choose):
    candidates, criteria, executable, basic_available = options_for(case, library)
    if len(criteria) == 1:
        return ChoiceResult(GAP), False
    obs = case.observation
    result = choose(
        "Select the option whose strategy fits the crossing marker. Coordinates are [column,row]. "
        "Use basic for an unobstructed route. If movement is blocked and a skill supports the present marker, "
        "select that skill even if it needs a change to handle the distance. "
        "Select gap when blocked and none of the skills supports the present marker.",
        {"goal": case.goal, "position": obs.position, "map": obs.tiles,
         "bridge": obs.find("="), "opening": obs.find("O")}, criteria,
    )
    return result, True


def resolve(case, original, slow, failure=None):
    marker = "bridge" if case.observation.find("=") else "opening"
    point = case.observation.find("=" if marker == "bridge" else "O")
    if slow is None:
        if original and execute_case(case, original)["success"]:
            return {"decision": "reuse"}, None
        if point is None:
            return {"decision": "blocked"}, None
        distance = abs(case.observation.position[1] - point[1])
        return {"decision": "revise", "crossing": marker, "max_row_distance": distance, "above": "DOWN", "below": "UP"}, None
    context = {
        "current": asdict(case), "marker": marker, "marker_position": point,
        "required_row_distance": abs(case.observation.position[1] - point[1]) if point else None,
    }
    if failure:
        context["failed_replays"] = failure
    if original is not None:
        context["original"] = {"body": original.body, "source": asdict(original.source)}
    task = (
        "Review the original. Return {\"decision\":\"reuse\"} only if it already works. Preserve the original source."
        if original else "Build a new crossing skill for the current marker."
    )
    return slow.ask_json_with_usage(
        f"{task} Rows increase downward. Align vertically with the marker, then basic movement resumes. "
        "Return one compact JSON object. For a candidate use keys decision (revise), crossing (bridge or opening), "
        "max_row_distance (integer 1 to 8), above and below (UP or DOWN). "
        "'above' is the move when the agent's row number is smaller than the marker's row; "
        "'below' is the move when it is larger. "
        "If impossible, return {\"decision\":\"blocked\"}.\n"
        f"{json.dumps(context, separators=(',', ':'))}"
    )


def measure_resolution(case, original, slow, feedback):
    start = perf_counter()
    try:
        proposal, usage = resolve(case, original, slow, feedback)
    except LLMError as error:
        proposal, usage = error, None
    return proposal, usage, perf_counter() - start


def run_case(case, library, selection, threshold, resolver, *, reroute=None, verify_gap=False, prior_replays=()):
    started = perf_counter()
    candidates, _, executable, basic_available = options_for(case, library)
    route = gate(selection, candidates, executable, basic_available, threshold)
    if verify_gap and route.branch == "adapt" and not basic_available and not any(
        case.observation.find("=" if skill.body["crossing"] == "bridge" else "O") for skill in candidates.values()
    ):
        route = replace(route, branch="synthesize", reason="no_compatible_crossing", skill=None)
    result = {"branch": route.branch, "reason": route.reason, "selection": asdict(selection),
              "slow_calls": 0, "slow_seconds": 0.0, "replay_seconds": 0.0, "slow_usage": [],
              "replay": list(prior_replays), "accepted_revision": False}
    active = route.skill
    if route.branch == "adapt" and reroute is not None:
        start = perf_counter()
        try:
            alternate, _ = choose_route(case, library, reroute)
        except LLMError as error:
            result.update(slow_calls=1, slow_seconds=perf_counter() - start, slow_usage=[None])
            return finish(result, started, {"success": False, "status": "model_error", "error": str(error)})
        result.update(slow_calls=1, slow_seconds=perf_counter() - start, slow_usage=[alternate.usage])
        active = candidates.get(alternate.choice)
        if alternate.choice == BASIC and basic_available:
            active = None
        elif active is None or alternate.choice not in executable:
            return finish(result, started, {"success": False, "status": "reroute_blocked"})
    elif route.branch in ("adapt", "synthesize"):
        feedback = [check for check in prior_replays[-1] if not check["passed"]] if prior_replays else None
        for _ in range(len(prior_replays), 2):
            result["slow_calls"] += 1
            proposal, usage, seconds = resolver(case, route.skill, feedback)
            result["slow_seconds"] += seconds
            result["slow_usage"].append(usage)
            if isinstance(proposal, LLMError):
                return finish(result, started, {"success": False, "status": "model_error", "error": str(proposal)})
            if proposal.get("decision") == "reuse" and route.skill and route.skill.policy.name in executable:
                active = route.skill
                break
            if proposal.get("decision") != "revise":
                return finish(result, started, {"success": False, "status": "review_blocked"})
            history = (*route.skill.history, case) if route.skill else ()
            source = route.skill.source if route.skill else case
            try:
                candidate = make_skill(proposal, source, history)
            except LLMError as error:
                return finish(result, started, {"success": False, "status": "invalid_candidate", "error": str(error)})
            if route.skill:
                candidate = replace(candidate, policy=replace(candidate.policy, name=route.skill.policy.name))
            else:
                existing = {skill.policy.name for skill in library}
                name = candidate.policy.name
                if name in existing:
                    index = next(i for i in range(2, len(existing) + 2) if f"{name}_{i}" not in existing)
                    candidate = replace(candidate, policy=replace(candidate.policy, name=f"{name}_{index}"))
            start = perf_counter()
            checks = replay(candidate, case, route.skill)
            result["replay_seconds"] += perf_counter() - start
            result["replay"].append(checks)
            feedback = [check for check in checks if not check["passed"]]
            if not feedback:
                active = candidate
                library[:] = [skill for skill in library if skill.policy.name != active.policy.name] + [active]
                result["accepted_revision"] = True
                break
        else:
            return finish(result, started, {"success": False, "status": "replay_rejected"})
    return finish(result, started, execute_case(case, active))


def finish(result, started, execution):
    return {**result, **execution, "seconds_after_route": perf_counter() - started}


def fixtures(split):
    if split == "dev":
        families = ((7, 3), (8, 4))
    else:
        families = ((10, 6), (12, 8))
    rows = []
    for index, (width, wall) in enumerate(families):
        geometry = {"width": width, "wall": wall, "reverse": bool(index)}
        above = index == 0
        rows.extend((
            (f"reuse_{index}", "reuse", scenario(1, below=above, **geometry)),
            (f"adapt_{index}", "adapt", scenario(3 if split == "heldout" else 2, below=above, **geometry)),
            (f"gap_{index}", "gap", scenario(2, marker="O", below=above, **geometry)),
            (f"ambiguous_{index}", "reuse", scenario(1, below=True, **geometry)),
        ))
        direct = list(scenario(1, **geometry).observation.tiles)
        direct[0] = direct[0].replace("~", ".")
        rows.append((f"basic_{index}", "basic", CoverageGap(*grid.load_map(tuple(direct)))))
    return rows


def local_choice(_instructions, state, criteria):
    if BASIC in criteria:
        return ChoiceResult(BASIC, 0.95)
    if NAME in criteria and state["opening"] is not None:
        return ChoiceResult(GAP, 0.95)
    if DETOUR in criteria:
        return ChoiceResult(DETOUR, 0.45)
    return ChoiceResult(NAME, 0.8 if "Ready to execute" in criteria[NAME] else 0.35)


def similarity_choice(_instructions, _state, criteria):
    goal = "cross the river using a bridge or opening" if BASIC not in criteria else "take the direct step using basic movement"

    terms = set(re.findall(r"\w+", goal.lower()))
    return ChoiceResult(max(criteria, key=lambda option: len(terms & set(re.findall(r"\w+", criteria[option].lower())))))


def study(thresholds, fast=None, slow=None):
    workers = 4 if fast else 1
    if slow is not None:
        slow = replace(slow, reasoning_effort="low")
    results = {}
    for split in ("dev", "heldout"):
        if split == "dev":
            methods = [(f"jev_{value}", value, fast.choose if fast else local_choice, None) for value in thresholds]
        else:
            selected, selection_cases = select_threshold(results["dev"])
            methods = [("jev_ungated", None, fast.choose if fast else local_choice, None)]
            if selected is not None:
                methods.append(("jev_gated", selected, fast.choose if fast else local_choice, None))
            methods.append(("similarity", None, similarity_choice, None))
            if slow is not None:
                methods.append(("deepseek_low", None, slow.choose, None))
                if selected is not None:
                    methods.append(("jev_slow_reroute", selected, fast.choose if fast else local_choice, slow.choose))
        with ThreadPoolExecutor(max_workers=workers) as pool:
            batches = pool.map(partial(evaluate_case, methods=methods, slow=slow), fixtures(split))
            results[split] = [row for batch in batches for row in batch]
    return {"live": fast is not None, "workers": workers, "development_thresholds": thresholds,
            "selected_threshold": selected, "threshold_selection_cases": selection_cases, **results}


def evaluate_case(fixture, methods, slow):
    label, expected, case = fixture
    rows, selections, proposals = [], {}, {}

    def resolver(current, original, feedback):
        nonlocal observed_slow_seconds
        key = (original.policy.name if original else None, json.dumps(feedback, sort_keys=True))
        if key not in proposals:
            proposals[key] = measure_resolution(current, original, slow, feedback)
            observed_slow_seconds += proposals[key][2]
        return proposals[key]

    for method, threshold, choose, reroute in methods:
        observed_slow_seconds = 0.0
        library = [starter()]
        if label.startswith("ambiguous"):
            library.append(distractor())
        if choose not in selections:
            start = perf_counter()
            try:
                selections[choose] = (*choose_route(case, library, choose), perf_counter() - start)
            except LLMError as error:
                selections[choose] = (str(error), True, perf_counter() - start)
        selection, called, seconds = selections[choose]
        row = {"case": label, "expected": expected, "method": method, "threshold": threshold,
               "route_calls": int(called), "route_seconds": seconds, "input": asdict(case)}
        if isinstance(selection, str):
            rows.append({**row, "success": False, "status": "model_error", "error": selection,
                         "end_to_end_seconds": seconds})
            continue
        outcome = run_case(case, library, selection, threshold, resolver, reroute=reroute,
                           verify_gap=method == "jev_validated_gap")
        if reroute and outcome["branch"] == "adapt":
            observed_slow_seconds = outcome["slow_seconds"]
        reused_seconds = max(0, outcome["slow_seconds"] - observed_slow_seconds)
        rows.append({**row, **outcome, "end_to_end_seconds": seconds + outcome["seconds_after_route"] + reused_seconds})
    return rows


def select_threshold(rows):
    pending = {row["case"] for row in rows if row["status"] == "model_error"}
    grouped = {}
    for row in rows:
        if row["case"] not in pending:
            grouped.setdefault(row["threshold"], []).append(row)
    if not grouped:
        return None, 0
    threshold = max(grouped, key=lambda value: score(grouped[value]))
    return threshold, len(grouped[threshold])


def score(rows):
    return (
        sum(row["success"] for row in rows),
        -sum(row.get("branch") == "skill" and not row["success"] for row in rows),
        -sum(row.get("slow_calls", 0) for row in rows),
        -rows[0]["threshold"],
    )


def run_study(values, live, parser):
    try:
        thresholds = tuple(dict.fromkeys(values))
        for value in thresholds:
            validate_threshold(value)
        fast = LLMClient.from_env("FAST", timeout=12) if live else None
        slow = LLMClient.from_env("SLOW", timeout=18) if live else None
        if fast is not None and not fast.is_system_one:
            raise ValueError("FAST must be a Jev System One model for the threshold sweep")
        print(json.dumps(study(thresholds, fast, slow), indent=2))
    except (ValueError, LLMError) as error:
        parser.error(str(error))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--live", action="store_true")
    parser.add_argument("--threshold", type=float, nargs="+", default=DEFAULT_THRESHOLDS)
    parser.add_argument("--gap-audit", action="store_true", help="test the declared capability check on gap scenarios")
    args = parser.parse_args()
    if args.gap_audit:
        fast = LLMClient.from_env("FAST", timeout=12) if args.live else None
        slow = replace(LLMClient.from_env("SLOW", timeout=25), reasoning_effort="low") if args.live else None
        methods = [("jev_validated_gap", args.threshold[0], fast.choose if fast else local_choice, None)]
        gaps = [fixture for fixture in fixtures("heldout") if fixture[1] == "gap"]
        with ThreadPoolExecutor(max_workers=2) as pool:
            batches = pool.map(partial(evaluate_case, methods=methods, slow=slow), gaps)
            print(json.dumps({"live": args.live, "gap_audit": [row for batch in batches for row in batch]}, indent=2))
        return
    run_study(args.threshold, args.live, parser)


if __name__ == "__main__":
    main()
