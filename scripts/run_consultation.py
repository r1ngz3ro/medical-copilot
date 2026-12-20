"""Run the full workflow on one patient folder: doctor -> pharmacy -> final answer.

Usage:
    python -m scripts.run_consultation demo/patients/patient_02.txt
    python -m scripts.run_consultation demo/patients/patient_02.txt --json
"""

from __future__ import annotations

import argparse
import json
import logging
import sys
from pathlib import Path

from core.consultation import run_consultation
from core.errors import PipelineError


def render(r: dict) -> str:
    d, t = r["doctor"], r["timings"]
    out = [f"== Doctor step: {d['diagnosis']}"]
    out.append(
        "   guidelines: " + ", ".join(f"{s['ref']} {s['anchor']}" for s in d["sources"])
    )
    out.append("\n== Pharmacy step")
    for p in r["pharmacy"]:
        refs = ", ".join(s["ref"] for s in p["sources"] if s.get("ref"))
        out.append(
            f"  • {p['dci']}: {p['verdict']} (coverage: {p['coverage']})  [{refs}]"
        )
        out.append(f"      Q: {p['question']}")
        out.append(f"      A: {p['answer']}")
        if p["dosing"]:
            out.append(f"      dose: {p['dosing']}")
    out.append("\n== Final answer\n")
    out.append(r["final"])
    out.append(
        "\n== Timings  "
        + " · ".join(f"{k[:-3]} {v / 1000:.1f}s" for k, v in t.items())
        + f"  ({r['model']})"
    )
    return "\n".join(out)


def main(argv: list[str]) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("folder", type=Path)
    ap.add_argument("--json", action="store_true", help="print the raw result as JSON")
    args = ap.parse_args(argv[1:])
    logging.disable(logging.INFO)
    try:
        result = run_consultation(args.folder.read_text(encoding="utf-8"))
    except PipelineError as e:
        print(f"Error: {e}", file=sys.stderr)
        return 1
    print(
        json.dumps(result, ensure_ascii=False, indent=2)
        if args.json
        else render(result)
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main(sys.argv))
