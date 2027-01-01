"""Test this checkout even if an editable install points to another clone."""

from __future__ import annotations

import os
import sys

_SRC = os.path.abspath(
    os.path.join(os.path.dirname(os.path.abspath(__file__)), os.pardir, "src")
)

if _SRC not in sys.path[:1]:
    sys.path.insert(0, _SRC)
