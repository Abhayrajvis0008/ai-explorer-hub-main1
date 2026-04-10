"""Normalize dataset preview rows to match header width (fixes ragged CSV-style rows)."""
from __future__ import annotations

import json
import sys
from pathlib import Path

DATASETS = Path(__file__).resolve().parent / "data" / "datasets.json"


def main() -> int:
    if not DATASETS.is_file():
        print("Missing", DATASETS, file=sys.stderr)
        return 1
    rows = json.loads(DATASETS.read_text(encoding="utf-8"))
    out = []
    for d in rows:
        prev = d.get("preview")
        if not prev or not isinstance(prev, list) or not prev:
            prev = [["A", "B"], ["—", "—"]]
        header = prev[0]
        if not isinstance(header, list) or not header:
            header = ["A", "B"]
            body = prev
            prev = [header] + (body if len(body) else [["—", "—"]])
        w = len(header)
        fixed_prev = [list(header)]
        for r in prev[1:]:
            if not isinstance(r, list):
                r = [str(r)]
            rr = [str(x) for x in r]
            if len(rr) < w:
                rr = rr + ["—"] * (w - len(rr))
            else:
                rr = rr[:w]
            fixed_prev.append(rr)
        d2 = dict(d)
        d2["preview"] = fixed_prev
        out.append(d2)
    DATASETS.write_text(json.dumps(out, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"Normalized {len(out)} datasets -> {DATASETS}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
