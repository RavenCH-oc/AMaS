"""Run the Discord bot with ``python -m bot``."""

import asyncio
import logging

from main import main
from services.observability.logging_config import configure_logging


async def run() -> int:
    try:
        await main()
    except RuntimeError as error:
        logging.getLogger(__name__).critical(
            "Bot startup failed error_type=%s reason=%s.",
            type(error).__name__,
            error,
        )
        return 1
    return 0


if __name__ == "__main__":
    configure_logging()
    raise SystemExit(asyncio.run(run()))
