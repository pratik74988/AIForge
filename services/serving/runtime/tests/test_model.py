
import asyncio
import os
import unittest
from unittest.mock import patch

from kserve import InferInput, InferRequest
from kserve.errors import InvalidInput, ModelNotFound
from kserve.errors import (
    generic_exception_handler,
    invalid_input_handler,
    model_not_found_handler,
)

from serving.runtime import capture
from serving.runtime.model import SkopsModel


class TestSkopsModel(unittest.TestCase):

    @classmethod
    def setUpClass(cls):
        model_path = os.getenv(
            "MODEL_PATH",
            "/mnt/models/model.skops",
        )
        cls.model = SkopsModel(
            name="aiforge-test-model",
            model_path=model_path,
        )

        cls.instance = {
            "date": "2014-05-02T00:00:00",
            "bedrooms": 3,
            "bathrooms": 2,
            "sqft_living": 1800,
            "sqft_lot": 5000,
            "floors": 1,
            "waterfront": 0,
            "view": 0,
            "condition": 3,
            "sqft_above": 1500,
            "sqft_basement": 300,
            "yr_built": 1990,
            "yr_renovated": 0,
            "street": "123 Main St",
            "city": "Seattle",
            "statezip": "WA 98103",
            "country": "USA",
        }

    def test_model_loads_successfully(self):
        self.assertTrue(self.model.ready)
        self.assertEqual(len(self.model.feature_names), 17)

    def test_v1_prediction(self):
        response = self.model.predict({
            "instances": [self.instance]
        })

        self.assertIn("predictions", response)
        self.assertEqual(len(response["predictions"]), 1)
        self.assertIsInstance(
            response["predictions"][0],
            (int, float),
        )

    def test_v2_prediction(self):
        string_features = {
            "date", "street", "city", "statezip", "country"
        }

        inputs = []

        for name, value in self.instance.items():
            datatype = "BYTES" if name in string_features else "FP64"

            inputs.append(
                InferInput(
                    name=name,
                    shape=[1],
                    datatype=datatype,
                    data=[value],
                )
            )

        request = InferRequest(
            model_name="aiforge-test-model",
            infer_inputs=inputs,
        )

        response = self.model.predict(request)
        result = response.to_dict()

        prediction = result["outputs"][0]["data"][0]

        self.assertIsInstance(prediction, (int, float))
        self.assertEqual(result["model_name"], "aiforge-test-model")

    def test_v1_and_v2_predictions_match(self):
        v1_response = self.model.predict({
            "instances": [self.instance]
        })

        string_features = {
            "date", "street", "city", "statezip", "country"
        }

        inputs = [
            InferInput(
                name=name,
                shape=[1],
                datatype="BYTES" if name in string_features else "FP64",
                data=[value],
            )
            for name, value in self.instance.items()
        ]

        v2_response = self.model.predict(
            InferRequest(
                model_name="aiforge-test-model",
                infer_inputs=inputs,
            )
        )

        v1_prediction = v1_response["predictions"][0]
        v2_prediction = v2_response.to_dict()["outputs"][0]["data"][0]

        self.assertAlmostEqual(v1_prediction, v2_prediction, places=6)

    def test_missing_features_are_rejected(self):
        invalid_instance = dict(self.instance)
        del invalid_instance["bedrooms"]

        with self.assertRaisesRegex(ValueError, "Missing"):
            self.model.predict({
                "instances": [invalid_instance]
            })

    def test_unexpected_features_are_rejected(self):
        invalid_instance = dict(self.instance)
        invalid_instance["unknown_feature"] = 123

        with self.assertRaisesRegex(ValueError, "unexpected"):
            self.model.predict({
                "instances": [invalid_instance]
            })

    def test_untrusted_skops_types_are_rejected(self):
        with patch(
            "serving.runtime.model.sio.get_untrusted_types",
            return_value=["malicious.module.Type"],
        ):
            with self.assertRaisesRegex(
                ValueError,
                "unapproved Skops types",
            ):
                SkopsModel(
                    name="unsafe-model",
                    model_path=str(self.model.model_path),
                )

    def test_v1_empty_instances_are_rejected(self):
        with self.assertRaisesRegex(
            InvalidInput, "non-empty instances list"
        ):
            self.model.predict({"instances": []})

    def test_v1_empty_dataframe_is_rejected(self):
        with self.assertRaisesRegex(
            InvalidInput, "cannot be empty"
        ):
            self.model.predict({"instances": [{}]})

    def test_v1_instances_not_a_list_are_rejected(self):
        with self.assertRaisesRegex(
            InvalidInput, "non-empty instances list"
        ):
            self.model.predict({"instances": "not-a-list"})

    def test_v1_non_dict_instances_are_rejected(self):
        with self.assertRaisesRegex(InvalidInput, "named features"):
            self.model.predict({"instances": [21, 30000, "Pune"]})

    def test_v2_missing_inputs_are_rejected(self):
        request = InferRequest(
            model_name="aiforge-test-model", infer_inputs=[]
        )
        with self.assertRaisesRegex(
            InvalidInput, "at least one input"
        ):
            self.model.predict(request)

    def test_unexpected_prediction_exception_propagates(self):
        # An unexpected internal prediction error is not a validation error,
        # so it propagates unchanged for KServe to return HTTP 500.
        with patch.object(
            self.model.model, "predict", side_effect=RuntimeError("boom")
        ):
            with self.assertRaisesRegex(RuntimeError, "boom"):
                self.model.predict({"instances": [self.instance]})

    def test_invalid_input_maps_to_client_error_status(self):
        # KServe maps InvalidInput to HTTP 400 (BAD_REQUEST) through its
        # invalid_input_handler. Validation errors are client errors, not 500.
        # NOTE: KServe's installed handler uses HTTP 400, not HTTP 422.
        response = asyncio.run(
            invalid_input_handler(None, InvalidInput("bad input"))
        )
        self.assertEqual(response.status_code, 400)
        self.assertIn("bad input", response.body.decode())

    def test_model_not_found_maps_to_404(self):
        response = asyncio.run(
            model_not_found_handler(None, ModelNotFound("missing-model"))
        )
        self.assertEqual(response.status_code, 404)

    def test_unexpected_exception_maps_to_500(self):
        response = asyncio.run(
            generic_exception_handler(None, RuntimeError("internal boom"))
        )
        self.assertEqual(response.status_code, 500)


def test_enqueue_capture_records_excludes_features_by_default() -> None:
    """capture_features disabled: features_json is None in enqueued records."""
    import pandas as pd

    from serving.runtime.model import _enqueue_capture_records

    os.environ["AIFORGE_CAPTURE_FEATURES_ENABLED"] = "false"
    os.environ["AIFORGE_DEPLOYMENT_ID"] = "dep-1"

    captured = []

    def fake_enqueue(*, prediction_id, model_version, protocol, features_json, prediction_value, predicted_at):
        captured.append(features_json)

    capture.enqueue = fake_enqueue  # type: ignore[assignment]

    df = pd.DataFrame({"feature1": [1.0, 2.0], "email": ["a@b.com", "c@d.com"]})
    predictions = [0.0, 1.0]

    _enqueue_capture_records(
        dataframe=df,
        predictions=predictions,
        protocol="v2",
        predicted_at=0.0,
    )

    # Both records should have features_json=None (feature capture disabled)
    assert captured == [None, None]


def test_enqueue_capture_records_includes_features_when_enabled() -> None:
    """capture_features enabled: features_json is included in enqueued records."""
    import pandas as pd

    from serving.runtime.model import _enqueue_capture_records

    os.environ["AIFORGE_CAPTURE_FEATURES_ENABLED"] = "true"
    os.environ["AIFORGE_DEPLOYMENT_ID"] = "dep-2"

    captured = []

    def fake_enqueue(*, prediction_id, model_version, protocol, features_json, prediction_value, predicted_at):
        captured.append(features_json)

    capture.enqueue = fake_enqueue  # type: ignore[assignment]

    df = pd.DataFrame({"feature1": [1.0, 2.0], "feature2": [3.0, 4.0]})
    predictions = [0.0, 1.0]

    _enqueue_capture_records(
        dataframe=df,
        predictions=predictions,
        protocol="v2",
        predicted_at=0.0,
    )

    # Both records should have features_json with the data
    assert len(captured) == 2
    assert captured[0] == {"feature1": 1.0, "feature2": 3.0}
    assert captured[1] == {"feature1": 2.0, "feature2": 4.0}


if __name__ == "__main__":
    unittest.main()
