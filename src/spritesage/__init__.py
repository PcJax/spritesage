"""Sprite Sage application package."""

# PySide6 6.8 adds a typing.Self to Python 3.10's typing module that typing.Union rejects.
# typing_extensions adopts typing.Self when it exists, which breaks importing Torch 2
# (BEN2 on Apple Silicon) after Qt. Loading it first keeps its own working Self.
import typing_extensions as _typing_extensions  # noqa: F401

__version__ = "0.2.0"
