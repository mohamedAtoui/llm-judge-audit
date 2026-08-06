import json

import pytest

from judge_audit.dataset import DatasetError, Record, dataset_hash, load_dataset

GOOD = {
    "id": "001",
    "prompt": "q",
    "answer_a": "a text",
    "answer_b": "b text",
    "better": "a",
    "category": "factual",
}


def write(tmp_path, *records, name="data.jsonl"):
    path = tmp_path / name
    lines = [r if isinstance(r, str) else json.dumps(r) for r in records]
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")
    return path


def test_loads_valid_records(tmp_path):
    path = write(tmp_path, GOOD, {**GOOD, "id": "002", "better": "b"})
    records = load_dataset(path)
    assert [r.id for r in records] == ["001", "002"]
    assert records[0].better == "a"
    assert records[1].category == "factual"


def test_blank_lines_are_skipped(tmp_path):
    path = write(tmp_path, GOOD, "", {**GOOD, "id": "002"}, "   ")
    assert len(load_dataset(path)) == 2


def test_category_defaults(tmp_path):
    record = {k: v for k, v in GOOD.items() if k != "category"}
    assert load_dataset(write(tmp_path, record))[0].category == "uncategorized"


def test_limit_truncates(tmp_path):
    path = write(tmp_path, GOOD, {**GOOD, "id": "002"}, {**GOOD, "id": "003"})
    assert len(load_dataset(path, limit=2)) == 2


def test_missing_file():
    with pytest.raises(DatasetError, match="dataset not found"):
        load_dataset("does/not/exist.jsonl")


def test_empty_file(tmp_path):
    path = tmp_path / "empty.jsonl"
    path.write_text("", encoding="utf-8")
    with pytest.raises(DatasetError, match="no records"):
        load_dataset(path)


def test_invalid_json_reports_line_number(tmp_path):
    path = write(tmp_path, GOOD, "{not json", {**GOOD, "id": "003"})
    with pytest.raises(DatasetError, match="line 2: invalid JSON"):
        load_dataset(path)


def test_non_object_line_reports_line_number(tmp_path):
    path = write(tmp_path, GOOD, "[1, 2, 3]")
    with pytest.raises(DatasetError, match="line 2: expected an object"):
        load_dataset(path)


def test_missing_field_reports_line_number_and_field(tmp_path):
    broken = {k: v for k, v in GOOD.items() if k != "answer_b"}
    path = write(tmp_path, GOOD, broken)
    with pytest.raises(DatasetError, match=r"line 2: answer_b: Field required"):
        load_dataset(path)


def test_bad_better_value_reports_line_number(tmp_path):
    path = write(tmp_path, {**GOOD, "better": "c"})
    with pytest.raises(DatasetError, match="line 1: better:"):
        load_dataset(path)


def test_empty_string_field_is_rejected(tmp_path):
    path = write(tmp_path, {**GOOD, "prompt": ""})
    with pytest.raises(DatasetError, match="line 1: prompt:"):
        load_dataset(path)


def test_unknown_field_is_rejected(tmp_path):
    path = write(tmp_path, {**GOOD, "sccore": 1})
    with pytest.raises(DatasetError, match="line 1: sccore:"):
        load_dataset(path)


def test_duplicate_id_reports_both_lines(tmp_path):
    path = write(tmp_path, GOOD, {**GOOD, "prompt": "other"})
    with pytest.raises(DatasetError, match=r"line 2: duplicate id '001', first seen on line 1"):
        load_dataset(path)


def test_worse_and_answer_helpers():
    record = Record(**GOOD)
    assert record.worse == "b"
    assert record.answer("a") == "a text"
    assert record.answer("b") == "b text"
    assert Record(**{**GOOD, "better": "b"}).worse == "a"


def test_dataset_hash_is_stable_and_content_sensitive(tmp_path):
    a = load_dataset(write(tmp_path, GOOD, name="a.jsonl"))
    b = load_dataset(write(tmp_path, GOOD, name="b.jsonl"))
    c = load_dataset(write(tmp_path, {**GOOD, "prompt": "different"}, name="c.jsonl"))
    assert dataset_hash(a) == dataset_hash(b)
    assert dataset_hash(a) != dataset_hash(c)


def test_shipped_example_dataset_is_valid():
    records = load_dataset("data/example.jsonl")
    assert len(records) == 12
    assert len({r.category for r in records}) == 3
    # Labels are balanced so position bias is measurable rather than confounded.
    assert sum(1 for r in records if r.better == "a") == 6
