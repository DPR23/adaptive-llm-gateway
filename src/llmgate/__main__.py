"""Command line entry point: ``python -m llmgate --config config/demo.yaml``."""

from __future__ import annotations

import argparse

import uvicorn

from llmgate.api import create_app
from llmgate.config import load_config
from llmgate.observability import configure_logging


def main() -> None:
    parser = argparse.ArgumentParser(prog="llmgate", description="OpenAI-compatible LLM gateway")
    parser.add_argument("--config", required=True, help="path to the YAML config")
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--port", type=int, default=8000)
    args = parser.parse_args()
    try:
        app = create_app(load_config(args.config))
    except (OSError, ValueError) as error:
        parser.error(f"{args.config}: {error}")
    configure_logging()
    # Without a limit, one endless stream would block the shutdown forever.
    uvicorn.run(app, host=args.host, port=args.port, log_config=None, timeout_graceful_shutdown=30)


if __name__ == "__main__":
    main()
