"""Convenience root entry point for AI Book Assistant."""

from __future__ import annotations

import sys

from app.main import main

if __name__ == "__main__":
    raise SystemExit(main(sys.argv[1:]))
