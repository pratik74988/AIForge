
import os
import unittest
from unittest.mock import patch

from kserve import InferInput, InferRequest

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


if __name__ == "__main__":
    unittest.main()
