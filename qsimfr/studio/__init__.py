"""Local researcher workbench: a FastAPI service plus a dependency-free browser UI."""

from . import service

__all__ = ["service", "create_app"]


def create_app(**kwargs):
    from .server import create_app as _create

    return _create(**kwargs)
