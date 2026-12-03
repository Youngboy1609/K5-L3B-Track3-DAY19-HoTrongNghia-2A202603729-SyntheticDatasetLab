import json
import unittest

from environment import make_task, render_prompt, verify


def output_for(pairs):
    return json.dumps({"assignments": [{"slot": slot, "staff": staff} for slot, staff in pairs]})


def sample_task():
    return {
        "seed": 7,
        "difficulty": "easy",
        "slots": [
            {"id": "D1_OPEN", "day": 1, "kind": "OPEN"},
            {"id": "D1_CLOSE", "day": 1, "kind": "CLOSE"},
            {"id": "D2_OPEN", "day": 2, "kind": "OPEN"},
            {"id": "D2_CLOSE", "day": 2, "kind": "CLOSE"},
        ],
        "staff": [
            {"id": "A", "can_open": True, "available": ["D1_OPEN", "D1_CLOSE", "D2_OPEN", "D2_CLOSE"], "min_shifts": 1, "max_shifts": 2},
            {"id": "B", "can_open": True, "available": ["D1_OPEN", "D1_CLOSE", "D2_OPEN", "D2_CLOSE"], "min_shifts": 1, "max_shifts": 2},
            {"id": "C", "can_open": False, "available": ["D1_OPEN", "D1_CLOSE", "D2_OPEN", "D2_CLOSE"], "min_shifts": 0, "max_shifts": 2},
            {"id": "D", "can_open": False, "available": ["D1_OPEN", "D1_CLOSE", "D2_OPEN", "D2_CLOSE"], "min_shifts": 0, "max_shifts": 2},
        ],
    }


def has_feasible_assignment(task):
    """Independent small backtracking check for generated task feasibility."""
    slots = task["slots"]
    staff = task["staff"]
    counts = {person["id"]: 0 for person in staff}
    worked_days = {person["id"]: set() for person in staff}

    def search(index):
        if index == len(slots):
            return all(person["min_shifts"] <= counts[person["id"]] <= person["max_shifts"] for person in staff)
        slot = slots[index]
        for person in staff:
            sid = person["id"]
            if (slot["id"] not in person["available"] or counts[sid] >= person["max_shifts"]
                    or slot["day"] in worked_days[sid]
                    or (slot["kind"] == "OPEN" and not person["can_open"])):
                continue
            counts[sid] += 1
            worked_days[sid].add(slot["day"])
            if search(index + 1):
                return True
            counts[sid] -= 1
            worked_days[sid].remove(slot["day"])
        return False

    return search(0)


class EnvironmentTests(unittest.TestCase):
    def test_hand_authored_task_accepts_two_valid_assignments_and_renders_prompt(self):
        task = sample_task()
        self.assertEqual(verify(task, output_for([
            ("D1_OPEN", "A"), ("D1_CLOSE", "C"), ("D2_OPEN", "B"), ("D2_CLOSE", "D"),
        ])), (True, "ok"))
        self.assertEqual(verify(task, output_for([
            ("D1_OPEN", "B"), ("D1_CLOSE", "D"), ("D2_OPEN", "A"), ("D2_CLOSE", "C"),
        ])), (True, "ok"))
        self.assertIsInstance(render_prompt(task), str)
        self.assertTrue(render_prompt(task).strip())

    def test_accepts_only_strict_json_object_schema(self):
        cases = [
            ("not json", "invalid_json"),
            ('{"assignments": [], "extra": 1}', "invalid_schema"),
            ('{"assignments": {}}', "invalid_schema"),
            ('{"assignments": [{"slot": "D1_OPEN", "staff": "A", "extra": 1}]}', "invalid_schema"),
            ('{"assignments": [{"slot": 1, "staff": "A"}]}', "invalid_schema"),
            ('{"assignments": [], "assignments": []}', "invalid_schema"),
            ('{"assignments": [{"slot": "D1_OPEN", "slot": "D1_CLOSE", "staff": "A"}]}', "invalid_schema"),
            ('[]', "invalid_schema"),
        ]
        for raw, reason in cases:
            with self.subTest(raw=raw):
                self.assertEqual(verify(sample_task(), raw), (False, reason))

    def test_rejects_excessively_nested_json_without_raising(self):
        raw = "[" * 2000 + "]" * 2000
        self.assertEqual(verify(sample_task(), raw), (False, "invalid_json"))

    def test_assignment_validation_reason_tokens(self):
        task = sample_task()
        cases = [
            ([ ("D1_OPEN", "A"), ("D1_OPEN", "B"), ("D2_OPEN", "B"), ("D2_CLOSE", "D") ], "duplicate_slot"),
            ([ ("D1_OPEN", "A"), ("D1_CLOSE", "C"), ("D2_OPEN", "B") ], "missing_slot"),
            ([ ("D1_OPEN", "A"), ("D1_CLOSE", "C"), ("D2_OPEN", "B"), ("D2_CLOSE", "D"), ("NOPE", "A") ], "unknown_slot"),
            ([ ("D1_OPEN", "A"), ("D1_CLOSE", "C"), ("D2_OPEN", "B"), ("D2_CLOSE", "NOPE") ], "unknown_staff"),
            ([ ("D1_OPEN", "A"), ("D1_CLOSE", "A"), ("D2_OPEN", "B"), ("D2_CLOSE", "C") ], "double_booked"),
            ([ ("D1_OPEN", "A"), ("D1_CLOSE", "C"), ("D2_OPEN", "D"), ("D2_CLOSE", "B") ], "opening_skill"),
            ([ ("D1_OPEN", "A"), ("D1_CLOSE", "C"), ("D2_OPEN", "B"), ("D2_CLOSE", "D") ], "unavailable"),
        ]
        for pairs, reason in cases:
            with self.subTest(reason=reason):
                case_task = sample_task()
                if reason == "unavailable":
                    case_task["staff"][2]["available"].remove("D1_CLOSE")
                self.assertEqual(verify(case_task, output_for(pairs)), (False, reason))

    def test_shift_quota_reason_for_minimum_violation(self):
        task = sample_task()
        task["staff"][3]["min_shifts"] = 1
        self.assertEqual(verify(task, output_for([
            ("D1_OPEN", "A"), ("D1_CLOSE", "C"), ("D2_OPEN", "B"), ("D2_CLOSE", "C"),
        ])), (False, "shift_quota"))

    def test_generated_tasks_have_expected_shape_and_are_feasible(self):
        for difficulty, days in (("easy", 2), ("medium", 3), ("hard", 4)):
            for seed in (0, 1, 17, 2026):
                with self.subTest(difficulty=difficulty, seed=seed):
                    task = make_task(seed, difficulty)
                    self.assertEqual(task["seed"], seed)
                    self.assertEqual(task["difficulty"], difficulty)
                    self.assertEqual(len(task["staff"]), 4)
                    self.assertEqual(len(task["slots"]), days * 2)
                    self.assertTrue(has_feasible_assignment(task))


if __name__ == "__main__":
    unittest.main()
