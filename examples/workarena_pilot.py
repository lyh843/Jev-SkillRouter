"""Run one WorkArena++ L2 warranty retrieval task through BrowserGym."""

import argparse
import json
import logging
import re
from contextlib import redirect_stderr, redirect_stdout
from io import StringIO
from time import perf_counter
from urllib.parse import urlencode, urlsplit

from skill_router.gated import Judgment, Skill, execute_skill
from skill_router.llm import LLMClient
from skill_router.policy import Policy
from skill_router.router import CoverageGap

TASK = "GetWarrantyExpirationDateTask"
LIST_PATH = "/alm_hardware_list.do"


def run(seed, client, result):
    from browsergym.core.env import BrowserEnv
    from browsergym.workarena.tasks.compositional.warranty_check import GetWarrantyExpirationDateTask, fake

    fake.seed_instance(seed)
    env = BrowserEnv(task_entrypoint=GetWarrantyExpirationDateTask, headless=True, action_mapping=None)
    start = perf_counter()
    observations = {}
    result["trace"] = []

    def step(action):
        obs, reward, terminated, _, _ = env.step(action)
        if obs.get("last_action_error"):
            raise RuntimeError("browser action failed")
        return reward, terminated

    try:
        result["stage"] = "reset"
        obs, _ = env.reset(seed=seed)
        goal = obs["goal"]
        match = re.search(r"Find the warranty expiration date for ([\w -]+)'s laptop", goal, re.I)
        if match is None:
            # L2 can expose the Assigned to filter instruction instead of the short goal.
            match = re.search(r'Assigned to["\']?\s+(?:is|=|equals)\s+["\']([\w -]+)["\']', goal, re.I)
        if match is None:
            raise RuntimeError("warranty owner was absent from the observed goal")
        owner = match[1]
        origin = urlsplit(env.page.url)
        if origin.scheme != "https" or not (origin.hostname or "").endswith(".service-now.com"):
            raise RuntimeError("the starting page is not the benchmark instance")
        url = origin._replace(
            path=LIST_PATH, query=urlencode({"sysparm_query": f"assigned_to.name={owner}"}), fragment="",
        ).geturl()

        def read_fields():
            page = env.page
            headings = page.locator("#hdr_alm_hardware th")
            headings.first.wait_for(timeout=12000)
            row = page.locator(".list2_body tr[record_class=alm_hardware]").first
            row.wait_for(timeout=10000)
            cells = row.locator("td")
            result = {}
            for index in range(min(headings.count(), cells.count())):
                field = headings.nth(index).get_attribute("name")
                if field:
                    result[field] = cells.nth(index).inner_text().strip()
            if "warranty_expiration" not in result:
                link = row.locator('a[href*="alm_hardware.do"]').first
                if not link.count():
                    raise RuntimeError("hardware record link is absent")
                href = link.get_attribute("href")
                if not href or not href.startswith(("/alm_hardware.do?", "alm_hardware.do?")):
                    raise RuntimeError("hardware link is outside the expected record route")
                form = origin._replace(path="/" + href.lstrip("/").split("?")[0], query=href.split("?", 1)[1]).geturl()
                step(f"page.goto({form!r})")
                value = page.locator('[id="alm_hardware.warranty_expiration"]')
                value.wait_for(timeout=10000)
                result["warranty_expiration"] = value.input_value()
            return result

        def advance(state, action):
            if state == "start" and action == "filter_hardware":
                result["stage"] = "read_hardware"
                step(f"page.goto({url!r})")
                observations["fields"] = read_fields()
                result["trace"].append({"action": action, "status": "fields_read"})
                return "fields"
            if state == "fields" and action in observations["fields"]:
                result["stage"] = "submit"
                answer = observations["fields"][action]
                if not answer:
                    return None
                reward, terminated = step(f"send_message_to_user({answer!r})")
                result.update(reward=reward, terminated=terminated, field=action)
                result["trace"].append({"action": "submit_field", "reward": reward})
                return "done"
            return None

        def judgment(_goal, state):
            if state != "fields":
                return None
            descriptions = {
                "warranty_expiration": "Date when the hardware warranty ends",
                "assigned_to": "Person assigned to the hardware",
                "asset_tag": "Inventory tag of the hardware asset",
                "install_status": "Current hardware lifecycle state",
            }
            criteria = {field: text for field, text in descriptions.items() if field in observations["fields"]}
            if len(criteria) == 1:
                return None
            return Judgment(
                "Which field should answer the task?", {"request": "Find the date when the laptop warranty expires."},
                {field: field for field in criteria}, criteria,
            )

        skill = Skill(
            Policy("read_warranty", lambda _goal, state: state in ("start", "fields"),
                   lambda _goal, state: state == "done",
                   lambda _goal, state: "filter_hardware" if state == "start" else "warranty_expiration"),
            "Open the assigned hardware list, identify the requested field, and submit its value.",
            {"steps": ["filter_hardware", "submit_field"]}, CoverageGap(TASK, "start"), (),
            lambda _goal, _state: True, judgment if client else None,
        )
        def choose(instructions, state, criteria):
            judgment_start = perf_counter()
            response = client.choose(instructions, state, criteria)
            result["judgment_seconds"] = perf_counter() - judgment_start
            result["trace"].append({"action": "select_field", "field": response.choice})
            return response

        execution = execute_skill(skill, TASK, "start", advance, 2, choose if client else None)
        result.update(execution=execution.status, steps=len(execution.steps),
                      judgment_calls=len(execution.judgments),
                      confidence=[entry.confidence for entry in execution.judgments],
                      judgment_usage=[entry.usage for entry in execution.judgments],
                      seconds=perf_counter() - start, success=result.get("reward") == 1)
    finally:
        env.close()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--hybrid", action="store_true")
    args = parser.parse_args()
    result = {"task": TASK, "level": 2, "seed": args.seed, "hybrid": args.hybrid}
    logging.disable(logging.CRITICAL)
    try:
        # Benchmark setup emits instance-specific details. Publish only the structured result.
        with redirect_stdout(StringIO()), redirect_stderr(StringIO()):
            run(args.seed, LLMClient.from_env("FAST", timeout=15) if args.hybrid else None, result)
    except Exception as error:
        result.update(success=False, error=type(error).__name__)
    print(json.dumps(result, indent=2))
    if not result["success"]:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
