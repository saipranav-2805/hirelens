"""Tests for the benchmark evaluation dataset and structure."""

import json
import os
import pytest

DATASET_PATH = "evaluation/dataset.json"


def test_dataset_exists_and_valid_json():
    assert os.path.exists(DATASET_PATH), "dataset.json must exist in evaluation/"
    with open(DATASET_PATH, "r", encoding="utf-8") as f:
        data = json.load(f)
    
    assert isinstance(data, list)
    assert len(data) >= 5, "Dataset must have at least 5 benchmark test cases"
    
    required_keys = {
        "id",
        "title",
        "job_description",
        "resume_text",
        "expected_score_range",
        "expected_shortlist",
        "expected_verdict",
        "rationale"
    }

    for case in data:
        assert required_keys.issubset(case.keys()), f"Missing keys in case {case.get('id')}"
        assert len(case["expected_score_range"]) == 2
        assert case["expected_score_range"][0] <= case["expected_score_range"][1]
        assert isinstance(case["expected_shortlist"], bool)
        assert len(case["resume_text"].strip()) > 50
        assert len(case["job_description"].strip()) > 20
