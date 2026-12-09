"""Compare DeepSeek low and high on the existing routing fixtures."""

import json
import platform
from dataclasses import replace
from time import time

from examples.todo_study import routing_study
from skill_router.llm import LLMClient


def main():
    base = LLMClient.from_env("SLOW", timeout=15)
    if "deepseek" not in base.model.casefold():
        raise SystemExit("This study requires a DeepSeek model in SLOW_LLM_MODEL")
    runs = []
    for index in range(3):
        order = ("low", "high") if index % 2 == 0 else ("high", "low")
        clients = [replace(base, reasoning_effort=effort) for effort in order]
        start = time()
        runs.append({
            "round": index + 1,
            "order": order,
            "started_unix": start,
            "routing": routing_study(*clients),
        })
    public_model = base.model if base.model in ("deepseek-flash", "deepseek-v4-pro") else "configured-deepseek"
    print(json.dumps({
        "python": platform.python_version(),
        "model": public_model,
        "model_tier": "SLOW",
        "request_settings": {effort: {"reasoning_effort": effort} for effort in ("low", "high")},
        "timeout_seconds": base.timeout,
        "runs": runs,
    }, indent=2))


if __name__ == "__main__":
    main()
