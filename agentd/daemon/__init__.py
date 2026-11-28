"""FastAPI daemon server and background lifecycle package."""

from agentd.daemon.app import create_app

__all__ = ["create_app"]
