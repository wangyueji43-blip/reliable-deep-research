"""Launch the research workspace on loopback with a persistent local demo database."""

import asyncio
import os
import sys
from pathlib import Path

import pgserver
import uvicorn


def main():
    data = Path(os.environ.get("LOCALAPPDATA", Path.home())) / "ReliableResearch" / "pgdata"
    data.parent.mkdir(parents=True, exist_ok=True)
    with pgserver.get_server(data, cleanup_mode="stop") as server:
        os.environ["CHECKPOINT_DB_URI"] = server.get_uri()
        os.environ.setdefault("MCP_ENABLED", "false")
        from api.main import app

        config = uvicorn.Config(app, host="127.0.0.1", port=8765, loop="asyncio")
        if sys.platform == "win32":
            asyncio.set_event_loop_policy(asyncio.WindowsSelectorEventLoopPolicy())
        asyncio.run(uvicorn.Server(config).serve())


if __name__ == "__main__":
    main()
