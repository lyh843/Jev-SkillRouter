"""Retry archived request errors with the original choices and prompts."""

import argparse
import json
import re
import sys
from collections import Counter, defaultdict
from concurrent.futures import ThreadPoolExecutor, as_completed
from dataclasses import asdict, replace
from pathlib import Path
from time import perf_counter

from examples.gated_gridworld import (
    distractor, fixtures, options_for, run_case, select_threshold, starter,
)
from skill_router.gated import BASIC, GAP
from skill_router.llm import ChoiceResult, LLMClient, LLMError

ARCHIVE = Path("docs/research/2026-12-01-confidence-gate")
TRANSPORT = re.compile(r"^(?:FAST|SLOW) model (?:could not be reached or timed out|returned HTTP (?:408|429|5\d\d))$")


def request_error(row):
    return row.get("status") == "model_error" and bool(TRANSPORT.fullmatch(row.get("error", "")))


def original_choice(case, library, choose, revised):
    _, criteria, _, _ = options_for(case, library)
    for name, text in criteria.items():
        if name not in (GAP, BASIC):
            description = text.rsplit(" This skill's crossing marker is absent.", 1)[0]
            if description != text:
                criteria[name] = f"{description} Needs a change before execution."
    if len(criteria) == 1:
        return ChoiceResult(GAP), False
    if revised:
        obs = case.observation
        return choose(
            "Select the option whose strategy fits the crossing marker. Coordinates are [column,row]. "
            "Use basic for an unobstructed route. If movement is blocked and a skill supports the present marker, "
            "select that skill even if it needs a change to handle the distance. "
            "Select gap when blocked and none of the skills supports the present marker.",
            {"goal": case.goal, "position": obs.position, "map": obs.tiles,
             "bridge": obs.find("="), "opening": obs.find("O")}, criteria,
        ), True
    return choose(
        "Choose how to progress toward the goal. Coordinates are [column,row]. "
        "'~' is water, '=' is a bridge and 'O' is an opening. "
        "A related skill may be adapted when its existing crossing and movement strategy fit. "
        "Use gap if the available skills have no suitable crossing strategy.",
        asdict(case), criteria,
    ), True


def original_prompt(case, original, feedback, revised):
    if not revised:
        context = {"current": asdict(case), "feedback": feedback}
        if original is not None:
            context["original"] = {"body": original.body, "source": asdict(original.source)}
        return (
            "Review a Gridworld skill. '#' is unused, '~' is impassable, '=' is a bridge, 'O' is an opening. "
            "Coordinates are [column,row], rows increase downward. The skill moves vertically toward the crossing row; "
            "basic movement takes over after alignment. Return JSON. Choose decision 'reuse' when the original is suitable, "
            "'blocked' when no candidate can be proposed, or 'revise' with crossing ('bridge' for = or 'opening' for O), "
            "max_row_distance (integer 1 to 8), above and below (move names UP, DOWN, LEFT or RIGHT). "
            "A revision must preserve behavior for the original source map. "
            f"Context: {json.dumps(context)}"
        )
    obs = case.observation
    marker = "bridge" if obs.find("=") else "opening"
    point = obs.find("=" if marker == "bridge" else "O")
    context = {"current": asdict(case), "marker": marker, "marker_position": point,
               "required_row_distance": abs(obs.position[1] - point[1]) if point else None}
    if feedback:
        context["failed_replays"] = feedback
    if original is not None:
        context["original"] = {"body": original.body, "source": asdict(original.source)}
        task = 'Review the original. Return {"decision":"reuse"} only if it already works. Preserve the original source.'
    else:
        task = "Build a new crossing skill for the current marker."
    return (
        f"{task} Rows increase downward. Align vertically with the marker, then basic movement resumes. "
        "Return one compact JSON object. For a candidate use keys decision (revise), crossing (bridge or opening), "
        "max_row_distance (integer 1 to 8), above and below (UP or DOWN). "
        'If impossible, return {"decision":"blocked"}.\n'
        f"{json.dumps(context, separators=(',', ':'))}"
    )


def retry(job, timeouts, fast, slow):
    archive, split, label, operation, rows = job
    old = rows[0]
    case = next(case for name, _, case in fixtures(split) if name == label)
    if "input" in old:
        assert json.loads(json.dumps(asdict(case))) == old["input"]
    library = [starter()]
    if label.startswith("ambiguous"):
        library.append(distractor())
    revised = archive != "exploratory-live"
    attempts = []

    def call(tier, submit):
        base = fast if tier == "FAST" else slow
        for timeout in timeouts:
            started = perf_counter()
            error = None
            try:
                value = submit(replace(base, timeout=timeout))
            except LLMError as exc:
                value = error = exc
            elapsed = perf_counter() - started
            attempts.append({"tier": tier, "timeout": timeout, "seconds": elapsed, "error": str(error) if error else None})
            if not error or not TRANSPORT.fullmatch(str(error)):
                break
        return value, elapsed

    def resolver(current, original, feedback):
        prompt = original_prompt(current, original, feedback, revised)
        value, seconds = call("SLOW", lambda client: client.ask_json_with_usage(prompt))
        if isinstance(value, LLMError):
            return value, None, seconds
        return *value, seconds

    def reselect(_instructions, _state, _criteria):
        value, _ = call("SLOW", lambda client: original_choice(case, library, client.choose, revised)[0])
        if isinstance(value, LLMError):
            raise value
        return value

    route_seconds = None
    if operation == "route-fast":
        value, route_seconds = call("FAST", lambda client: original_choice(case, library, client.choose, revised)[0])
        result = ({"success": False, "status": "model_error", "error": str(value)}
                  if isinstance(value, LLMError)
                  else run_case(case, library, value, old.get("threshold"), resolver))
    else:
        selection = ChoiceResult(**old["selection"])
        result = run_case(case, library, selection, old.get("threshold"), resolver,
                          reroute=reselect if operation == "reselect" else None,
                          prior_replays=old.get("replay", ()))
        assert result["branch"] == old["branch"], (archive, split, label, operation)
    result.update({"archive": archive, "split": split, "case": label, "operation": operation,
                   "methods": [row.get("method") for row in rows], "attempts": attempts})
    if route_seconds is not None:
        result["route_seconds"] = route_seconds
    print(archive, split, label, operation, result["status"], flush=True, file=sys.stderr)
    return result


def jobs():
    grouped = defaultdict(list)
    for archive in ("exploratory-live", "revised-live", "synthesis-initial"):
        data = json.loads((ARCHIVE / f"{archive}.json").read_text())
        splits = {"heldout": data["cases"]} if archive == "synthesis-initial" else data
        for split in ("dev", "heldout"):
            for row in splits.get(split, ()):
                if not request_error(row):
                    continue
                operation = row.get("branch", "route-fast")
                if row.get("method") == "jev_slow_reroute" and operation == "adapt":
                    operation = "reselect"
                name = row.get("selection", {}).get("choice") if operation == "adapt" else None
                grouped[archive, split, row["case"], operation, name].append(row)
    for (archive, split, label, operation, _), rows in grouped.items():
        for row in rows[1:]:
            assert row.get("replay") == rows[0].get("replay")
        yield archive, split, label, operation, rows


def summarize(path):
    with path.open() as file:
        retries = [json.loads(line) for line in file if line.strip()]
    replacements = {}
    for row in retries:
        for method in row["methods"]:
            key = row["archive"], row["split"], row["case"], method
            assert key not in replacements, key
            replacements[key] = row

    reports = {}
    for archive in ("exploratory-live", "revised-live"):
        document = json.loads((ARCHIVE / f"{archive}.json").read_text())
        report = {}
        for split in ("dev", "heldout"):
            methods = defaultdict(list)
            for row in document[split]:
                key = archive, split, row["case"], row["method"]
                retry = replacements.get(key)
                if retry:
                    assert request_error(row)
                    updated = {**row, "success": retry["success"], "status": retry["status"],
                               "error": retry.get("error"), "branch": retry.get("branch")}
                    updated["slow_calls"] = retry.get("slow_calls", 0) + len(row.get("replay", ()))
                else:
                    updated = row
                methods[row["method"]].append(updated)
            report[split] = {method: counts(rows) for method, rows in methods.items()}
            if split == "dev":
                rows = [row for method_rows in methods.values() for row in method_rows]
                selected, complete = select_threshold(rows)
                report["threshold_selection"] = {
                    "archived": document["selected_threshold"],
                    "recalculated": selected,
                    "complete_for_all_thresholds": complete,
                    "pending_cases": sorted({row["case"] for row in rows if row["status"] == "model_error"}),
                }
        reports[archive] = report
    return {
        "retry_operations": len(retries),
        "affected_rows": len(replacements),
        "outcomes": dict(Counter(outcome(row) for row in retries)),
        "affected_row_outcomes": dict(Counter(outcome(row) for row in replacements.values())),
        "request_attempts": sum(len(row["attempts"]) for row in retries),
        "request_errors": sum(bool(row["error"]) for retry in retries for row in retry["attempts"]),
        **reports,
    }


def outcome(row):
    if request_error(row):
        return "pending_request"
    if row["status"] == "model_error":
        return "response_error"
    return "success" if row["success"] else "failure"


def counts(rows):
    outcomes = Counter(outcome(row) for row in rows)
    return {
        "total": len(rows),
        "success": outcomes["success"],
        "failure": outcomes["failure"],
        "pending_request": outcomes["pending_request"],
        "response_error": outcomes["response_error"],
        "slow_calls": sum(row.get("slow_calls", 0) for row in rows),
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--timeouts", type=int, nargs="+", default=(45, 75))
    parser.add_argument("--workers", type=int, default=3)
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument("--output", type=Path, help="write each completed retry as JSON Lines")
    mode.add_argument("--summarize", type=Path, help="recalculate scores from a completed retry log")
    args = parser.parse_args()
    if args.summarize:
        print(json.dumps(summarize(args.summarize), indent=2))
        return
    if args.workers < 1 or min(args.timeouts) < 1:
        parser.error("workers and timeouts must be positive")
    fast = LLMClient.from_env("FAST", timeout=25)
    slow = replace(LLMClient.from_env("SLOW", timeout=25), reasoning_effort="low")
    with args.output.open("x") as output, ThreadPoolExecutor(max_workers=args.workers) as pool:
        futures = [pool.submit(retry, job, args.timeouts, fast, slow) for job in jobs()]
        for future in as_completed(futures):
            row = future.result()
            output.write(json.dumps(row) + "\n")
            output.flush()


if __name__ == "__main__":
    main()
