
import argparse
import os

import kserve
from kserve import ModelServer, logging

from serving.runtime.model import SkopsModel


def main():
    parser = argparse.ArgumentParser(
        parents=[kserve.model_server.parser]
    )
    args, _ = parser.parse_known_args()

    if args.configure_logging:
        logging.configure_logging(args.log_config_file)

    model_name = os.getenv("MODEL_NAME", args.model_name)
    model_path = os.getenv("MODEL_PATH", "/mnt/models/model.skops")

    model = SkopsModel(
        name=model_name,
        model_path=model_path,
    )

    ModelServer().start([model])


if __name__ == "__main__":
    main()

