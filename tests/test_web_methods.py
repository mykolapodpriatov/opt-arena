"""The browser traces use the same method ids as the Python package."""

from __future__ import annotations

import re
from pathlib import Path

from opt_arena.run import ALL_METHODS

_COLORS = re.compile(
    r"export const COLORS[^{]*\{(?P<body>[^}]+)\}",
)
_KEY = re.compile(r"^\s*([A-Za-z_][A-Za-z0-9_]*)\s*:", re.MULTILINE)


def test_web_color_keys_match_python_method_ids() -> None:
    source = (Path(__file__).resolve().parents[1] / "web" / "src" / "methods.ts").read_text()
    found = _COLORS.search(source)
    assert found is not None, "COLORS block missing from web/src/methods.ts"
    keys = _KEY.findall(found.group("body"))
    assert keys, "COLORS block has no keys"
    assert set(keys) == set(ALL_METHODS)
