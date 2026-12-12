"""Tests for the X-ray vs EHR vs combined comparison rows shown in the UI."""
import numpy as np

from ui_charts import build_comparison_rows, comparison_figure, finding_label, wrap_label

CLASSES = np.array(["RPDA", "cardiomegaly", "eRPDA"])  # sklearn classes_ is a numpy array
NAMES = {"cardiomegaly": "Enlarged heart", "eRPDA": "Pulmonary artery enlargement"}


def _rows():
    return build_comparison_rows(
        CLASSES,
        detected_yolo={"eRPDA": 0.577, "cardiomegaly": 0.331},
        ehr_probs=[0.1, 0.7, 0.2],
        fusion_results={"RPDA": 0.02, "cardiomegaly": 0.405, "eRPDA": 0.502},
        display_names=NAMES,
    )


def test_rows_sorted_by_combined_score_descending():
    assert [r["class"] for r in _rows()] == ["eRPDA", "cardiomegaly", "RPDA"]


def test_class_missing_from_yolo_scores_zero_and_is_flagged():
    rpda = next(r for r in _rows() if r["class"] == "RPDA")
    assert rpda["xray"] == 0.0
    assert rpda["xray_detected"] is False
    assert all(r["xray_detected"] for r in _rows() if r["class"] != "RPDA")


def test_combined_comes_from_fusion_results_and_ehr_follows_class_order():
    by_cls = {r["class"]: r for r in _rows()}
    assert by_cls["eRPDA"]["combined"] == 50.2
    assert by_cls["cardiomegaly"]["combined"] == 40.5
    assert by_cls["cardiomegaly"]["ehr"] == 70.0
    assert by_cls["eRPDA"]["xray"] == 57.7


def test_labels_are_plain_strings_and_readable():
    assert finding_label(np.str_("eRPDA"), NAMES) == "Pulmonary artery enlargement (eRPDA)"
    assert finding_label("RPDA", NAMES) == "RPDA"
    assert all(type(r["class"]) is str for r in _rows())
    assert "<br>" in wrap_label("Pulmonary artery enlargement (eRPDA)")


def test_figure_has_three_series_with_distinct_patterns():
    fig = comparison_figure(_rows())
    assert [t.name for t in fig.data] == ["X-ray detector", "EHR model", "Combined demo score"]
    assert len({t.marker.pattern.shape for t in fig.data}) == 3
