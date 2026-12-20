"""Run the doctor step on one patient folder and print each stage.

Usage:
    python -m scripts.run_doctor demo/patients/patient_01.txt
    python -m scripts.run_doctor demo/patients/patient_01.txt --json
"""

from __future__ import annotations

import argparse
import json
import logging
import sys
import textwrap
from pathlib import Path

from core.doctor.consult import run_doctor
from core.errors import PipelineError


def _wrap(text: str, indent: str = "  ") -> str:
    return textwrap.fill(
        text, width=100, initial_indent=indent, subsequent_indent=indent
    )


def render(r: dict) -> str:
    c, t = r["case"], r["timings"]
    out = ["== Extracted case"]
    profile = [
        f"{c.get('age')} ans" if c.get("age") else None,
        c.get("sex"),
        f"{c.get('weight_kg')} kg" if c.get("weight_kg") else None,
        f"grossesse {c['pregnancy']}" if c.get("pregnancy") else None,
        f"rein: {c['renal']}" if c.get("renal") else None,
    ]
    out.append("  " + " · ".join(p for p in profile if p))
    out.append(f"  Motif : {c['chief_complaint']}")
    for label, key in (
        ("Allergies", "allergies"),
        ("Traitements", "current_meds"),
        ("Comorbidités", "comorbidities"),
        ("Éléments clés", "key_findings"),
    ):
        if c.get(key):
            out.append(f"  {label} : " + "; ".join(c[key]))

    out.append("\n== Retrieval queries")
    out += [f"  - {q}" for q in r["queries"]]
    out.append("\n== Guideline excerpts")
    for s in r["sources"]:
        where = " › ".join(x for x in (s["title"], s["section"]) if x)
        out.append(f"  [{s['ref']}] {where}  ({s['anchor']}, score {s['score']})")

    out.append(f"\n== Diagnostic : {r['diagnosis']}")
    out.append(_wrap(r["assessment"]))
    if r["red_flags_checked"]:
        out.append("\n== Signes de gravité vérifiés")
        out += [_wrap(f"- {x}") for x in r["red_flags_checked"]]
    if r["management"]:
        out.append("\n== Prise en charge")
        out += [_wrap(f"- {x}") for x in r["management"]]
    out.append("\n== Medication requests (→ pharmacy)")
    if not r["medication_requests"]:
        out.append("  (none)")
    for m in r["medication_requests"]:
        out.append(f"  • {m['dci']}  [{m['line']}]  {', '.join(m['refs'])}")
        out.append(_wrap(f"indication : {m['indication']}", "      "))
        out.append(
            _wrap(
                f"schéma (reco) : {m['guideline_regimen'] or '— (à demander à la pharmacie)'}",
                "      ",
            )
        )
        if m["patient_factors"]:
            out.append(
                _wrap("facteurs patient : " + "; ".join(m["patient_factors"]), "      ")
            )
        out.append(_wrap(f"→ pharmacien : {m['question_for_pharmacist']}", "      "))
    if r["missing_info"]:
        out.append("\n== Informations manquantes")
        out += [_wrap(f"- {x}") for x in r["missing_info"]]
    out.append(
        f"\n== Timings  extract {t['extract_ms']} ms · retrieve {t['retrieve_ms']} ms · "
        f"consult {t['consult_ms']} ms · total {t['total_ms']} ms  ({r['model']})"
    )
    return "\n".join(out)


def main(argv: list[str]) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("folder", type=Path)
    ap.add_argument("--json", action="store_true", help="print the raw result as JSON")
    args = ap.parse_args(argv[1:])
    logging.disable(logging.INFO)
    try:
        result = run_doctor(args.folder.read_text(encoding="utf-8"))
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
