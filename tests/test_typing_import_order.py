import subprocess
import sys


def test_typing_extensions_self_survives_pyside6_import():
    # Torch 2 builds typing.Union[..., typing_extensions.Self] at import time. PySide6 6.8
    # injects an incompatible typing.Self on Python 3.10, so the package must load
    # typing_extensions first; a fresh process checks the real import order.
    code = (
        "import spritesage\n"
        "from PySide6 import QtCore\n"
        "import typing, typing_extensions\n"
        "typing.Union[int, typing_extensions.Self]\n"
    )
    result = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True)
    assert result.returncode == 0, result.stderr
