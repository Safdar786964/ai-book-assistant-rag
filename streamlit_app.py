"""Root Streamlit entrypoint shim delegating to `app/ui/streamlit_app.py`."""

from __future__ import annotations

import runpy
from pathlib import Path

_TARGET = Path(__file__).resolve().parent / "app" / "ui" / "streamlit_app.py"
runpy.run_path(str(_TARGET), run_name="__main__")
