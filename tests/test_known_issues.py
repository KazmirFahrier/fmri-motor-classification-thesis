import json
from pathlib import Path

import yaml

from audit_motor_schedule import CLASSES, SET_A
from check_condition_set_transfer import RESULTS, compare
from check_event_file_order import (
    EVENT_FILE_FOR_SCAN, SCHEDULE, block_orders, corrected_records, wrapped_participants)


ROOT = Path(__file__).resolve().parents[1]


def schedule_records():
    return json.loads(SCHEDULE.read_text())["four_class_records"]


def test_only_two_participants_have_event_files_out_of_step():
    assert set(wrapped_participants(schedule_records())) == set(EVENT_FILE_FOR_SCAN)


def test_correction_moves_whole_runs_for_those_two_only():
    records = schedule_records()
    before, after = block_orders(records), block_orders(corrected_records(records))
    assert before.keys() == after.keys()
    for (person, scan), order in after.items():
        file = EVENT_FILE_FOR_SCAN.get(person, range(1, 7))[scan - 1]
        assert order == before[person, file]
    assert wrapped_participants(corrected_records(records)) == {}


def test_condition_sets_predict_most_transfer_directions():
    rows = compare(json.loads(RESULTS.read_text()))
    assert len(rows) == 30
    assert sum((mean > 0.5) == above for _, mean, above in rows) == 27
    # Left leg and forearm share a set, and so do right leg and upper arm.
    assert {CLASSES[name] for name in SET_A & CLASSES.keys()} == {0, 2}


def test_no_training_config_mirrors_left_and_right():
    for path in sorted((ROOT / "configs").glob("*.yaml")):
        augment = yaml.safe_load(path.read_text()).get("loader", {}).get("augment", {})
        assert not augment.get("random_flip", False), path.name
