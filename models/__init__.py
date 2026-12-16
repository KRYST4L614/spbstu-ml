"""Independent captioning models."""

from importlib import import_module
from pkgutil import iter_modules


def available_models():
    return [import_module(f"{__name__}.{info.name}") for info in iter_modules(__path__) if info.ispkg]
