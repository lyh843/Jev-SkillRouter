import unittest
from dataclasses import replace

from examples.gated_gridworld import NAME, make_skill, measure_resolution, replay, run_case, scenario, select_threshold, starter
from examples.gridworld import Observation
from skill_router.gated import BASIC, GAP, Judgment, execute_skill, gate
from skill_router.llm import ChoiceResult


class GatedSkillsTests(unittest.TestCase):
    def test_threshold_ranking_uses_common_completed_cases(self):
        rows = [
            {"case": "timeout", "threshold": 0.0, "status": "done", "success": True},
            {"case": "timeout", "threshold": 0.5, "status": "model_error", "success": False},
            {"case": "completed", "threshold": 0.0, "status": "stalled", "success": False},
            {"case": "completed", "threshold": 0.5, "status": "done", "success": True, "slow_calls": 1},
        ]
        self.assertEqual(select_threshold(rows), (0.5, 1))
        self.assertEqual(select_threshold(rows[:2]), (None, 0))

    def test_threshold_boundary_and_explicit_gap(self):
        skill = starter()
        candidates = {NAME: skill}
        for threshold, expected in ((None, "skill"), (0, "skill"), (0.5, "skill"), (0.51, "adapt")):
            self.assertEqual(gate(ChoiceResult(NAME, 0.5), candidates, {NAME}, False, threshold).branch, expected)
        self.assertEqual(gate(ChoiceResult(NAME, 1), candidates, set(), False, None).branch, "adapt")
        self.assertEqual(gate(ChoiceResult(NAME), candidates, {NAME}, False, 0).branch, "adapt")
        self.assertEqual(gate(ChoiceResult(BASIC, 0.1), candidates, {NAME}, True, 1).branch, "basic")
        self.assertEqual(gate(ChoiceResult(GAP, 0.1), candidates, {NAME}, False, 1).branch, "synthesize")
        with self.assertRaises(ValueError):
            gate(ChoiceResult(NAME, 0.5), candidates, {NAME}, False, float("nan"))

    def test_candidate_cannot_replace_skill_if_history_regresses(self):
        original = starter()
        current = scenario(2, below=True)
        body = {**original.body, "max_row_distance": 2, "above": "UP"}
        trace = replay(make_skill(body, original.source), current, original)
        self.assertEqual([item["passed"] for item in trace], [True, True, True, False])
        library = [original]
        feedbacks = []

        def propose(_case, _origin, feedback):
            feedbacks.append(feedback)
            return {"decision": "revise", **body}, None, 0

        result = run_case(current, library, ChoiceResult(NAME, 0.9), 0.5, propose)
        self.assertEqual(result["status"], "replay_rejected")
        self.assertEqual(library, [original])
        self.assertEqual([row["case"] for row in feedbacks[1]], ["history_0"])

    def test_resume_replay_preserves_the_first_rejection(self):
        original = starter()
        case = scenario(2, below=True)
        rejected_body = {**original.body, "max_row_distance": 2, "above": "UP"}
        rejected = replay(make_skill(rejected_body, original.source), case, original)
        feedbacks = []

        def propose(_case, _original, feedback):
            feedbacks.append(feedback)
            return {"decision": "revise", **original.body, "max_row_distance": 2}, None, 0

        library = [original]
        outcome = run_case(case, library, ChoiceResult(NAME, 0.5), 0.5, propose,
                           prior_replays=[rejected])
        self.assertEqual(feedbacks, [[row for row in rejected if not row["passed"]]])
        self.assertEqual(outcome["replay"][0], rejected)
        self.assertEqual(outcome["slow_calls"], 1)
        self.assertTrue(outcome["success"])

    def test_gap_keeps_old_skill_and_accepts_new_skill(self):
        original = starter()
        library = [original]
        case = scenario(2, marker="O")
        revision = {**original.body, "crossing": "opening", "max_row_distance": 2}
        result = run_case(case, library, ChoiceResult(GAP, 0.9), 0.5,
                          lambda *_: ({"decision": "revise", **revision}, None, 0))
        self.assertTrue(result["success"])
        self.assertTrue(result["accepted_revision"])
        self.assertEqual(library[0], original)
        self.assertEqual(len(library), 2)

    def test_capability_check_can_correct_related_but_incompatible_selection(self):
        case = scenario(2, marker="O")
        result = run_case(
            case, [starter()], ChoiceResult(NAME, 0.9), 0.5,
            lambda current, original, feedback: measure_resolution(current, original, None, feedback),
            verify_gap=True,
        )
        self.assertEqual(result["selection"]["choice"], NAME)
        self.assertEqual(result["reason"], "no_compatible_crossing")
        self.assertTrue(result["success"])

    def test_unresolvable_gap_returns_blocked(self):
        case = scenario(2, marker="~")
        result = run_case(case, [], ChoiceResult(GAP), 0.5,
                          lambda current, original, feedback: measure_resolution(current, original, None, feedback))
        self.assertEqual(result["reason"], "no_candidates")
        self.assertEqual(result["status"], "review_blocked")

    def test_adapted_skill_can_be_reused_without_another_model_call(self):
        original = starter()
        library = [original]
        current = scenario(3, below=True)
        revision = {**original.body, "max_row_distance": 3}
        adapted = run_case(current, library, ChoiceResult(NAME, 0.3), 0.5,
                           lambda *_: ({"decision": "revise", **revision}, None, 0))
        self.assertTrue(adapted["success"])
        self.assertTrue(adapted["accepted_revision"])
        self.assertEqual(library[0].source, original.source)
        self.assertEqual(library[0].history, (original.source, current))
        new_map = scenario(3, reverse=True, width=9, wall=4)
        reused = run_case(new_map, library, ChoiceResult(NAME, 0.5), 0.5, lambda *_: self.fail("unexpected model call"))
        self.assertTrue(reused["success"])
        self.assertEqual(reused["slow_calls"], 0)

    def test_executor_returns_latest_observation_and_judgment(self):
        skill = starter()
        source = skill.source
        original_step = skill.policy.step
        asked = Judgment("Which move?", {}, {"move": original_step(source.goal, source.observation)}, {"move": "Align"})
        skill = replace(skill, judgment=lambda _goal, _obs: asked)
        result = execute_skill(skill, source.goal, source.observation, Observation.move, 1,
                               lambda *_: ChoiceResult("move", 0.9))
        self.assertEqual(result.status, "done")
        self.assertNotEqual(result.observation, source.observation)
        self.assertEqual(len(result.judgments), 1)
        blocked = execute_skill(skill, source.goal, source.observation, lambda obs, _action: obs, 2,
                                lambda *_: ChoiceResult("move", 0.9))
        self.assertEqual(blocked.status, "stalled")
        self.assertEqual(blocked.observation, source.observation)


if __name__ == "__main__":
    unittest.main()
