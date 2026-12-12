"""Regression tests for the YOLO + EHR fusion (BUG-1) and per-class confidence (BUG-7)."""
import io
from pathlib import Path

import joblib
import pytest
import yaml

import multimodal_model as mm

ROOT = Path(__file__).resolve().parent.parent


class _Boxes:
    def __init__(self, cls, conf):
        self.cls = cls
        self.conf = conf

    def __len__(self):
        return len(self.cls)


class _Result:
    def __init__(self, cls, conf):
        self.boxes = _Boxes(cls, conf)

    def plot(self):
        return None


class _FakeYolo:
    names = {0: "RPDA", 1: "cardiomegaly", 2: "eRPDA"}

    def __init__(self, cls, conf):
        self._result = _Result(cls, conf)
        self.last_conf = None

    def __call__(self, image_path, conf):
        self.last_conf = conf
        return [self._result]


class _FakeEhr:
    classes_ = ["RPDA", "cardiomegaly", "eRPDA"]

    def predict_proba(self, rows):
        return [[0.1, 0.7, 0.2]]


def test_shipped_ehr_model_predicts_the_yolo_classes():
    """BUG-1: fusion looks YOLO scores up by EHR class name, so the class sets must match."""
    ehr_model = joblib.load(ROOT / "ehr_risk_prediction_model.pkl")
    yolo_names = yaml.safe_load((ROOT / "data.yaml").read_text(encoding="utf-8"))["names"]
    assert set(ehr_model.classes_) == set(yolo_names)
    # the shipped weights, not only data.yaml, must carry the same classes
    yolo = mm.load_yolo_model(str(ROOT / "yolo_medical.pt"))
    assert set(ehr_model.classes_) == set(yolo.names.values())


def test_fusion_refuses_mismatched_classes():
    """A class-name drift must fail loudly instead of scoring the X-ray as 0."""
    class _OtherEhr(_FakeEhr):
        classes_ = ["Asthma", "Diabetes", "Healthy"]

    with pytest.raises(ValueError, match="do not match"):
        mm.multimodal_predict(_FakeYolo([1], [0.9]), _OtherEhr(), "x.jpg", [0] * 9)


class _FeatEhr:
    feature_names_in_ = ["age", "heart_rate"]


def test_process_ehr_csv_rejects_missing_columns():
    """Zero-filled vitals score as a confident 'normal' finding, so missing columns must be refused."""
    with pytest.raises(ValueError, match="missing required columns: heart_rate"):
        mm.process_ehr_csv(_FeatEhr(), io.StringIO("age\n70\n"))


def test_process_ehr_csv_rejects_empty_values():
    with pytest.raises(ValueError, match="heart_rate"):
        mm.process_ehr_csv(_FeatEhr(), io.StringIO("age,heart_rate\n70,\n"))


def test_process_ehr_csv_reads_first_row():
    assert mm.process_ehr_csv(_FeatEhr(), io.StringIO("age,heart_rate\n70,90\n50,60\n")) == [70, 90]


def test_fusion_blends_yolo_and_ehr_confidence():
    yolo = _FakeYolo(cls=[1], conf=[0.9])
    fusion, top, _, _ = mm.multimodal_predict(yolo, _FakeEhr(), "x.jpg", [0] * 9, alpha=0.8)
    assert fusion["cardiomegaly"] == pytest.approx(0.8 * 0.9 + 0.2 * 0.7, abs=1e-3)
    assert fusion["RPDA"] == pytest.approx(0.2 * 0.1, abs=1e-3)
    assert top == "cardiomegaly"


def test_predict_image_keeps_highest_confidence_per_class():
    """BUG-7: a later, weaker box of the same class must not overwrite a stronger one."""
    yolo = _FakeYolo(cls=[1, 1], conf=[0.9, 0.4])
    scores, _, _ = mm.predict_image(yolo, "x.jpg")
    assert scores["cardiomegaly"] == pytest.approx(0.9)


def test_predict_image_uses_shared_threshold():
    """BUG-6: the screen and the fusion must use the same YOLO confidence threshold."""
    yolo = _FakeYolo(cls=[1], conf=[0.9])
    mm.predict_image(yolo, "x.jpg")
    assert yolo.last_conf == mm.YOLO_CONF
