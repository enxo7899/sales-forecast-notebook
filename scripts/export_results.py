"""Run the study and write docs/results.json, the only data file the demo page reads."""
from __future__ import annotations

import json
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from forecast.pipeline import run  # noqa: E402

OUT = ROOT / "docs" / "results.json"


def main() -> None:
    t0 = time.time()
    res = run().results
    OUT.parent.mkdir(exist_ok=True)
    OUT.write_text(json.dumps(res, separators=(",", ":"), ensure_ascii=False) + "\n", encoding="utf-8")
    m = res["metrics"]["overall"]
    print(f"wrote {OUT} ({OUT.stat().st_size // 1024} KB) in {time.time() - t0:.0f}s")
    print("overall WAPE  model {:.1%}  seasonal-naive {:.1%}  moving-avg {:.1%}".format(
        m["model"]["wape"], m["snaive"]["wape"], m["ma14"]["wape"]))


if __name__ == "__main__":
    main()
