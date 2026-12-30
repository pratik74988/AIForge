
import json
import os
import time
import uuid
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import skops.io as sio
from kserve import InferOutput, InferRequest, InferResponse, Model
from kserve.errors import InvalidInput

from serving.runtime import capture, metrics


def _excluded_columns() -> set[str]:
    raw = os.getenv("AIFORGE_EXCLUDED_COLUMNS", "")
    if not raw:
        return set()
    try:
        parsed = json.loads(raw)
        if isinstance(parsed, list):
            return {str(c) for c in parsed}
    except Exception:
        pass
    return set()


def _capture_features_enabled() -> bool:
    """Feature capture is opt-in: raw feature payloads are never captured
    unless explicitly enabled via AIFORGE_CAPTURE_FEATURES_ENABLED=true."""
    return os.getenv("AIFORGE_CAPTURE_FEATURES_ENABLED", "false").lower() in {
        "1", "true", "yes", "on",
    }


def _enqueue_capture_records(
    *,
    dataframe: pd.DataFrame,
    predictions: list[Any],
    protocol: str,
    predicted_at: float,
) -> None:
    """Enqueue sanitized prediction records for asynchronous ingestion.

    Excluded columns (PII) are stripped before enqueueing. Feature payloads
    are only included when AIFORGE_CAPTURE_FEATURES_ENABLED=true; otherwise
    features_json is None (only metadata is captured). Never blocks or
    raises; a full queue drops the record.
    """
    capture_features = _capture_features_enabled()
    if capture_features:
        excluded = _excluded_columns()
        feature_cols = [c for c in dataframe.columns if c not in excluded]
        features_records = dataframe[feature_cols].to_dict(orient="records")
    else:
        features_records = [None] * len(dataframe)

    for i, row_features in enumerate(features_records):
        prediction_value: dict[str, Any] | None = None
        try:
            prediction_value = {"value": predictions[i]}
        except Exception:
            prediction_value = None

        capture.enqueue(
            prediction_id=str(uuid.uuid4()),
            model_version=None,
            protocol=protocol,
            features_json=row_features,
            prediction_value=prediction_value,
            predicted_at=predicted_at,
        )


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
        try:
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
            metrics.MODEL_LOADED.labels(**metrics._runtime_labels()).set(1)
            return self.ready
        except Exception:
            metrics.MODEL_LOADED.labels(**metrics._runtime_labels()).set(0)
            raise

    def _validate_dataframe(self, dataframe: pd.DataFrame) -> pd.DataFrame:
        if dataframe.empty:
            raise InvalidInput("Inference input cannot be empty.")

        missing = set(self.feature_names) - set(dataframe.columns)
        unexpected = set(dataframe.columns) - set(self.feature_names)

        if missing or unexpected:
            raise InvalidInput(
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
            metrics.MODEL_LOADED.labels(**metrics._runtime_labels()).set(0)
            raise RuntimeError("Model is not ready.")

        protocol = "v2" if isinstance(payload, InferRequest) else "v1"
        labels = metrics.base_labels(protocol)
        start = time.perf_counter()
        outcome = "success"
        error_type: str | None = None
        batch_size = 0

        try:
            # KServe V2 protocol
            if isinstance(payload, InferRequest):
                if not payload.inputs:
                    raise InvalidInput(
                        "V2 request must contain at least one input."
                    )

                dataframe = self._validate_dataframe(payload.as_dataframe())
                batch_size = len(dataframe)

                predictions = np.asarray(
                    self.model.predict(dataframe)
                ).reshape(-1)

                output = InferOutput(
                    name="predictions",
                    shape=list(predictions.shape),
                    datatype="FP64",
                    data=predictions.astype(np.float64).tolist(),
                )

                _enqueue_capture_records(
                    dataframe=dataframe,
                    predictions=predictions.tolist(),
                    protocol="v2",
                    predicted_at=time.time(),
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
                    raise InvalidInput(
                        "V1 request must contain a non-empty instances list."
                    )

                if not all(isinstance(row, dict) for row in instances):
                    raise InvalidInput(
                        "Each V1 instance must contain named features."
                    )

                batch_size = len(instances)
                dataframe = self._validate_dataframe(
                    pd.DataFrame(instances)
                )

                predictions = self.model.predict(dataframe)

                _enqueue_capture_records(
                    dataframe=dataframe,
                    predictions=np.asarray(predictions).tolist(),
                    protocol="v1",
                    predicted_at=time.time(),
                )

                return {
                    "predictions": np.asarray(predictions).tolist()
                }

            raise InvalidInput(
                f"Unsupported inference payload: {type(payload).__name__}"
            )
        except InvalidInput:
            outcome = "error"
            error_type = "invalid_input"
            raise
        except RuntimeError:
            outcome = "error"
            error_type = "model_error"
            raise
        except Exception:
            outcome = "error"
            error_type = "internal"
            raise
        finally:
            duration = time.perf_counter() - start
            metrics.INFERENCE_REQUESTS_TOTAL.labels(
                **labels, outcome=outcome
            ).inc()
            metrics.INFERENCE_REQUEST_DURATION_SECONDS.labels(
                **labels
            ).observe(duration)
            if batch_size > 0:
                metrics.INFERENCE_BATCH_SIZE.labels(**labels).observe(
                    batch_size
                )
            if error_type is not None:
                metrics.INFERENCE_ERRORS_TOTAL.labels(
                    **labels, error_type=error_type
                ).inc()
