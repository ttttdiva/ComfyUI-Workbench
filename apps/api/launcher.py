"""Supervised Uvicorn entry point with an explicit graceful-stop channel."""

from __future__ import annotations

import argparse
import asyncio
import threading
from typing import Any

import uvicorn


async def serve_until_shutdown(app: Any, server: Any, shutdown_requested: threading.Event) -> None:
    """Run Uvicorn until its local launcher control event requests shutdown."""

    app.state.launcher_shutdown_requested = shutdown_requested
    server_task = asyncio.create_task(server.serve())
    try:
        while not server_task.done():
            if shutdown_requested.is_set():
                server.should_exit = True
            await asyncio.wait({server_task}, timeout=0.1)
        await server_task
    finally:
        app.state.launcher_shutdown_requested = None


async def serve(host: str, port: int) -> None:
    from apps.api.main import get_default_app

    app = get_default_app()
    shutdown_requested = threading.Event()
    config = uvicorn.Config(app, host=host, port=port, log_level="info")
    server = uvicorn.Server(config)
    await serve_until_shutdown(app, server, shutdown_requested)


def main() -> None:
    parser = argparse.ArgumentParser(description="Run the Generation Studio API under its launcher")
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--port", type=int, required=True)
    args = parser.parse_args()
    asyncio.run(serve(args.host, args.port))


if __name__ == "__main__":
    main()
