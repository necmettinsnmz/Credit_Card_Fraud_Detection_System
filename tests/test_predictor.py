import pytest

from fraud_detection.config import FEATURES
from fraud_detection.predictor import FraudPredictor
from fraud_detection.preprocessing import validate_payload


def _zero_transaction() -> dict[str, float]:
    return {name: 0.0 for name in FEATURES}


def test_validate_payload_rejects_missing_feature():
    tx = _zero_transaction()
    del tx["V14"]
    with pytest.raises(ValueError, match="V14"):
        validate_payload(tx)


def test_validate_payload_rejects_invalid_hour_and_negative_amount():
    tx = _zero_transaction()
    tx["Hour"] = 24
    with pytest.raises(ValueError, match="Hour"):
        validate_payload(tx)

    tx = _zero_transaction()
    tx["Amount"] = -5.0
    with pytest.raises(ValueError, match="Amount"):
        validate_payload(tx)


def test_predictor_scores_zero_vector_and_anomalous_vector():
    predictor = FraudPredictor()

    normal_res = predictor.predict(_zero_transaction())
    assert isinstance(normal_res.is_fraud, bool)
    assert normal_res.reconstruction_error >= 0.0
    assert 0.0 <= normal_res.risk_score <= 100.0
    assert len(normal_res.top_contributing_features) == 3

    anomalous = _zero_transaction()
    for i in range(1, 29):
        anomalous[f"V{i}"] = 12.0
    anomalous["Amount"] = 5000.0
    anomalous["Hour"] = 2

    fraud_res = predictor.predict(anomalous)
    assert fraud_res.is_fraud is True
    assert fraud_res.reconstruction_error > normal_res.reconstruction_error
