"""Infrastructure tests pass now. Core tests are xfail: remove the
xfail marker as you implement each TODO, and make them pass."""
import csv, json, pathlib
import numpy as np
import pytest

ROOT = pathlib.Path(__file__).resolve().parent.parent

def test_sample_manual_loads():
    pages = json.loads((ROOT/"data/sample_manual_pages.json").read_text())["pages"]
    assert len(pages) >= 5
    assert all("page" in p and "text" in p for p in pages)

def test_eval_template_shape():
    rows = list(csv.DictReader(open(ROOT/"data/eval_queries_template.csv")))
    assert rows and "expected_page" in rows[0] and "hazard" in rows[0]

@pytest.mark.xfail(reason="TODO Day 3: implement extract_features", strict=False)
def test_features_keys_and_rms():
    from vaaniops.features import extract_features
    feats = extract_features(np.ones(100))
    assert set(feats) == {"rms","kurtosis","crest_factor","skewness"}
    assert abs(feats["rms"] - 1.0) < 1e-9

@pytest.mark.xfail(reason="TODO Day 7: implement check_safety", strict=False)
def test_safety_gate_blocks_hazard():
    from vaaniops.safety import check_safety, LOTO_WARNING
    assert check_safety("open the live panel and check voltage") == LOTO_WARNING
    assert check_safety("what grease grade for this bearing?") is None

@pytest.mark.xfail(reason="TODO Days 5-6: implement chunk/retrieve", strict=False)
def test_retrieval_cites_page():
    from vaaniops.manual import chunk_pages, retrieve
    pages = json.loads((ROOT/"data/sample_manual_pages.json").read_text())["pages"]
    hits = retrieve(chunk_pages(pages), "lockout tagout before maintenance")
    assert hits and hits[0].page == 1