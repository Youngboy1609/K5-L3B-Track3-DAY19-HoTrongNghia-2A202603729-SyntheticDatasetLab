"""Synthetic cafe shift task generation and validation."""

import json
import random


DIFFICULTIES = {"easy": 2, "medium": 3, "hard": 4}
STAFF_IDS = ("A", "B", "C", "D")


def make_task(seed: int, difficulty: str) -> dict:
    """Create a feasible shift assignment task without exposing its witness."""
    if difficulty not in DIFFICULTIES:
        raise ValueError("difficulty must be easy, medium, or hard")

    rng = random.Random(seed)
    days = DIFFICULTIES[difficulty]
    slots = [
        {"id": "D%d_%s" % (day, kind), "day": day, "kind": kind}
        for day in range(1, days + 1)
        for kind in ("OPEN", "CLOSE")
    ]
    # Build a feasible witness privately: one eligible opener and a different
    # closer each day. Constraints below always retain this assignment.
    witness = {}
    counts = dict.fromkeys(STAFF_IDS, 0)
    for day in range(1, days + 1):
        opener = rng.choice(("A", "B"))
        closers = [staff_id for staff_id in STAFF_IDS if staff_id != opener]
        closer = rng.choice(closers)
        witness["D%d_OPEN" % day] = opener
        witness["D%d_CLOSE" % day] = closer
        counts[opener] += 1
        counts[closer] += 1

    availability_probability = {"easy": 0.82, "medium": 0.62, "hard": 0.43}[difficulty]
    staff = []
    for staff_id in STAFF_IDS:
        available = []
        for slot in slots:
            slot_id = slot["id"]
            if witness[slot_id] == staff_id or rng.random() < availability_probability:
                available.append(slot_id)

        # Quotas include the witness count and tighten as difficulty rises.
        minimum = 0 if counts[staff_id] == 0 else rng.randint(0, counts[staff_id])
        extra_capacity = {"easy": 2, "medium": 1, "hard": 0}[difficulty]
        maximum = min(days, counts[staff_id] + rng.randint(0, extra_capacity))
        staff.append({
            "id": staff_id,
            "can_open": staff_id in ("A", "B"),
            "available": available,
            "min_shifts": minimum,
            "max_shifts": maximum,
        })

    return {"seed": seed, "difficulty": difficulty, "slots": slots, "staff": staff}


def render_prompt(task: dict) -> str:
    """Render all task constraints and the exact required JSON response shape."""
    data = json.dumps(task, ensure_ascii=False, indent=2)
    return (
        "Schedule the cafe shifts using the task data below.\n"
        "Rules:\n"
        "- Assign exactly one staff member to every slot.\n"
        "- A staff member may work at most one shift per day.\n"
        "- Assign only staff listed as available for that slot.\n"
        "- OPEN shifts require can_open=true.\n"
        "- Each staff member must work between min_shifts and max_shifts, inclusive.\n"
        "Return only valid JSON with this exact schema and no extra fields:\n"
        '{"assignments":[{"slot":"D1_OPEN","staff":"A"}]}\n'
        "Task data:\n" + data
    )


def _reject_constant(value):
    raise ValueError("nonstandard JSON constant: " + value)


class _DuplicateKeyError(ValueError):
    pass


def _unique_object(pairs):
    result = {}
    for key, value in pairs:
        if key in result:
            raise _DuplicateKeyError("duplicate JSON object key")
        result[key] = value
    return result


def verify(task: dict, raw_output: str) -> tuple:
    """Validate a JSON assignment, returning a stable reason token."""
    try:
        parsed = json.loads(
            raw_output,
            object_pairs_hook=_unique_object,
            parse_constant=_reject_constant,
        )
    except _DuplicateKeyError:
        return False, "invalid_schema"
    except (TypeError, ValueError, RecursionError):
        return False, "invalid_json"

    if (not isinstance(parsed, dict) or set(parsed) != {"assignments"}
            or not isinstance(parsed["assignments"], list)):
        return False, "invalid_schema"
    assignments = parsed["assignments"]
    for item in assignments:
        if (not isinstance(item, dict) or set(item) != {"slot", "staff"}
                or not isinstance(item["slot"], str)
                or not isinstance(item["staff"], str)):
            return False, "invalid_schema"

    slots = task["slots"]
    staff = task["staff"]
    slot_by_id = {slot["id"]: slot for slot in slots}
    staff_by_id = {person["id"]: person for person in staff}
    assigned_slots = [item["slot"] for item in assignments]

    if any(slot_id not in slot_by_id for slot_id in assigned_slots):
        return False, "unknown_slot"
    if len(set(assigned_slots)) != len(assigned_slots):
        return False, "duplicate_slot"
    if set(assigned_slots) != set(slot_by_id):
        return False, "missing_slot"
    if any(item["staff"] not in staff_by_id for item in assignments):
        return False, "unknown_staff"

    counts = dict.fromkeys(staff_by_id, 0)
    worked_days = {staff_id: set() for staff_id in staff_by_id}
    for item in assignments:
        slot = slot_by_id[item["slot"]]
        person = staff_by_id[item["staff"]]
        staff_id = item["staff"]
        if slot["id"] not in person["available"]:
            return False, "unavailable"
        if slot["day"] in worked_days[staff_id]:
            return False, "double_booked"
        if slot["kind"] == "OPEN" and not person["can_open"]:
            return False, "opening_skill"
        worked_days[staff_id].add(slot["day"])
        counts[staff_id] += 1

    if any(not person["min_shifts"] <= counts[person["id"]] <= person["max_shifts"]
           for person in staff):
        return False, "shift_quota"
    return True, "ok"
