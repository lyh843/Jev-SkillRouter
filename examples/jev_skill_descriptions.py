"""Compare the original and implementation-grounded descriptions sent to Jev."""

import json

from examples.todo_study import BRIDGE, DESCRIPTIONS, DETOUR, routing_study
from skill_router.llm import LLMClient


IMPLEMENTATION_DESCRIPTIONS = {
    **DESCRIPTIONS,
    BRIDGE: (
        "Move vertically toward the row containing the bridge (=). Stop when aligned with that row. "
        "Basic movement then resumes."
    ),
    DETOUR: (
        "Move one row vertically away from the bridge (=), then stop. "
        "Basic movement resumes from the new row."
    ),
}
VARIANTS = {"original": DESCRIPTIONS, "implementation": IMPLEMENTATION_DESCRIPTIONS}


def main():
    client = LLMClient.from_env("FAST", timeout=15)
    if not client.is_system_one:
        raise SystemExit("This study requires Jev in FAST_LLM_MODEL")

    rounds = []
    for index in range(3):
        order = tuple(VARIANTS) if index % 2 == 0 else tuple(reversed(VARIANTS))
        rows_by_variant = {}
        for variant in order:
            episodes = routing_study(client, skill_descriptions=VARIANTS[variant])
            rows_by_variant[variant] = [row for row in episodes if row["method"] == "jev"]
        for original, revised in zip(rows_by_variant["original"], rows_by_variant["implementation"], strict=True):
            for key in ("case", "expected", "tiles", "start", "goal", "model_calls"):
                assert original[key] == revised[key]
            assert original["offered"].keys() == revised["offered"].keys()
            for name, (direction, description) in original["offered"].items():
                assert revised["offered"][name][0] == direction
                assert (revised["offered"][name][1] != description) == (name in (BRIDGE, DETOUR))
        rounds.append({"round": index + 1, "order": order, "episodes": rows_by_variant})

    print(json.dumps({"descriptions": VARIANTS, "rounds": rounds}, indent=2))


if __name__ == "__main__":
    main()
