
import uuid
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import skops.io as sio
from kserve import Model, InferRequest, InferResponse, InferOutput


class SkopsModel(Model):
    TRUSTED_TYPES = {"numpy.dtype"}

    def __init__(
        self,
        name: str,
        model_path: str = "/mnt/models/model.skops",
    ):
        super().__init__(name)

        self.model_path = Path(model_path)
        self.model = None
        self.feature_names: list[str] = []

        self.load()

    def load(self) -> bool:
        if not self.model_path.is_file():
            raise FileNotFoundError(
                f"Model artifact not found: {self.model_path}"
            )

        untrusted_types = set(
            sio.get_untrusted_types(file=self.model_path)
        )

        unexpected_types = untrusted_types - self.TRUSTED_TYPES

        if unexpected_types:
            raise ValueError(
                f"Model contains unapproved Skops types: "
                f"{sorted(unexpected_types)}"
            )

        self.model = sio.load(
            self.model_path,
            trusted=sorted(self.TRUSTED_TYPES),
        )

        if not callable(getattr(self.model, "predict", None)):
            raise TypeError("Loaded model does not support predict().")

        self.feature_names = list(
            getattr(self.model, "feature_names_in_", [])
        )

        if not self.feature_names:
            raise ValueError(
                "Model does not expose feature_names_in_."
            )

        self.ready = True
        return self.ready

    def _validate_dataframe(self, dataframe: pd.DataFrame) -> pd.DataFrame:
        if dataframe.empty:
            raise ValueError("Inference input cannot be empty.")

        missing = set(self.feature_names) - set(dataframe.columns)
        unexpected = set(dataframe.columns) - set(self.feature_names)

        if missing or unexpected:
            raise ValueError(
                f"Invalid input columns. "
                f"Missing: {sorted(missing)}; "
                f"unexpected: {sorted(unexpected)}"
            )

        return dataframe[self.feature_names]

    def predict(
        self,
        payload: Any,
        headers: dict | None = None,
        response_headers: dict | None = None,
    ):
        if not self.ready or self.model is None:
            raise RuntimeError("Model is not ready.")

        # KServe V2 protocol
        if isinstance(payload, InferRequest):
            dataframe = self._validate_dataframe(
                payload.as_dataframe()
            )

            predictions = np.asarray(
                self.model.predict(dataframe)
            ).reshape(-1)

            output = InferOutput(
                name="predictions",
                shape=list(predictions.shape),
                datatype="FP64",
                data=predictions.astype(np.float64).tolist(),
            )

            return InferResponse(
                response_id=str(uuid.uuid4()),
                model_name=self.name,
                infer_outputs=[output],
            )

        # KServe V1 protocol
        if isinstance(payload, dict):
            instances = payload.get("instances")

            if not isinstance(instances, list) or not instances:
                raise ValueError(
                    "V1 request must contain a non-empty instances list."
                )

            if not all(isinstance(row, dict) for row in instances):
                raise ValueError(
                    "Each V1 instance must contain named features."
                )

            dataframe = self._validate_dataframe(
                pd.DataFrame(instances)
            )

            predictions = self.model.predict(dataframe)

            return {
                "predictions": np.asarray(predictions).tolist()
            }

        raise ValueError(
            f"Unsupported inference payload: {type(payload).__name__}"
        )
