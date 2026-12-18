"""Reliable Deep Research Agent."""

from pathlib import Path

from dotenv import load_dotenv

# Prefer the repository configuration, preserving explicit process overrides.
_package = Path(__file__).resolve().parent
_root_env = _package.parent.parent / ".env"
load_dotenv(_root_env if _root_env.is_file() else _package / ".env")
