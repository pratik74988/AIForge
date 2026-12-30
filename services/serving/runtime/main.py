
import argparse
import os

import kserve
from kserve import ModelServer, logging

from serving.runtime import capture, metrics
from serving.runtime.model import SkopsModel


def main():
    parser = argparse.ArgumentParser(
        parents=[kserve.model_server.parser]
    )
    args, _ = parser.parse_known_args()

    if args.configure_logging:
        logging.configure_logging(args.log_config_file)

    # Prometheus exposition server on a dedicated port (:9090), isolated
    # from inference traffic (:8080). Runs in a background daemon thread.
    metrics_port = int(os.getenv("METRICS_PORT", "9090"))
    metrics.start_metrics_server(metrics_port)

    # Optional, non-blocking prediction capture. Starts only when
    # AIFORGE_INGEST_URL and AIFORGE_INGEST_TOKEN are both set (opt-in).
    capture_queue_maxsize = int(os.getenv("AIFORGE_CAPTURE_QUEUE_MAXSIZE", "1000"))
    capture_flush_interval = float(
        os.getenv("AIFORGE_CAPTURE_FLUSH_INTERVAL_SECONDS", "5")
    )
    capture.start_capture(
        queue_maxsize=capture_queue_maxsize,
        flush_interval_seconds=capture_flush_interval,
    )

    model_name = os.getenv("MODEL_NAME", args.model_name)
    model_path = os.getenv("MODEL_PATH", "/mnt/models/model.skops")

    model = SkopsModel(
        name=model_name,
        model_path=model_path,
    )

    ModelServer().start([model])


if __name__ == "__main__":
    main()

