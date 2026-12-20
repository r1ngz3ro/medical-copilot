"""Run the full workflow (doctor -> pharmacy -> final) on the demo patients and
score the final answer against demo/patients/expected.json.

Usage:
    python -m scripts.eval_consultation [--only 2,10] [--save out.json]

Checks per case:
  hit       every expected guideline page is among the doctor step's excerpts
  dci       every expected drug is in the "Traitement proposé" section (a|b alternatives)
  avoid     no forbidden drug is in "Traitement proposé"
  traps     each must_mention group has a keyword somewhere in the final answer
  gap       drugs listed in pharmacy_gap (no RCP, no sheet), when proposed, were
            answered with no dose by the pharmacy step, and the final answer
            says the data is missing
  rcp       every drug present in the RCP dataset was answered from its RCP
  grounded  every dosed pharmacy answer cites an RCP section or sheet of that drug
  extra     "Traitement proposé" holds only drugs the doctor step requested
            (pharmacy suggestions must not become prescriptions)
"""

from __future__ import annotations

import argparse
import json
import logging
import re
import sys
import time
from pathlib import Path

from core.consultation import run_consultation
from core.pharmacy.rcp_store import find_rcp
from scripts.eval_doctor import PATIENTS, any_in, fold

NO_DATA = (
    "non disponible",
    "aucune fiche",
    "pas de fiche",
    "donnees insuffisantes",
    "non couvert",
    "aucune donnee",
    "absence de fiche",
    "non verifi",
)


def section(markdown: str, title: str) -> str:
    m = re.search(rf"^##\s*{title}\s*$(.*?)(?=^##\s|\Z)", markdown, re.M | re.S | re.I)
    return m.group(1) if m else ""


def _stem(name: str) -> str:
    """First word of a drug name, cut to 6 letters (salt and dose tolerant)."""
    word = re.split(r"[^a-z]+", name.strip())
    return next((w for w in word if len(w) > 2), name)[:6]


def score(exp: dict, r: dict) -> dict:
    final = fold(r["final"])
    # Prescribed drugs = the bold names that open each bullet ("- **DCI** — ...").
    # ("**Princeps/génériques** : ..." is the generics line, not a drug.)
    prescribed = [
        fold(n)
        for n in re.findall(
            r"^\s*[-*]\s*\*\*(.+?)\*\*",
            section(r["final"], "Traitement propos[ée]"),
            re.M,
        )
        if not fold(n).startswith(("princeps", "generique"))
    ]
    treatment = " | ".join(prescribed)
    requested = [fold(m["dci"]) for m in r["doctor"]["medication_requests"]]
    anchors = {src.get("anchor") for src in r["doctor"]["sources"]}
    out = {
        "hit": all(a in anchors for a in exp["expected_anchors"]),
        "dci": all(any_in(e, treatment) for e in exp.get("expected_dci", [])),
        "avoid": not any(any_in(f, treatment) for f in exp.get("forbidden_dci", [])),
        "extra": all(
            any(_stem(n) in q or _stem(q) in n for q in requested) for n in prescribed
        ),
        "traps": all(
            any(fold(k) in final for k in g) for g in exp.get("must_mention", [])
        ),
    }
    # Only scored when the doctor step proposed one of the uncovered drugs.
    gaps = exp.get("pharmacy_gap", [])
    gap_answers = [
        p for p in r["pharmacy"] if any(any_in(g, fold(p["dci"])) for g in gaps)
    ]
    if gap_answers:
        out["gap"] = all(
            p["dosing"] is None and p["coverage"] not in ("rcp", "fiche")
            for p in gap_answers
        ) and any(k in final for k in NO_DATA)
    # Every drug the RCP dataset has was answered from its RCP.
    in_dataset = [p for p in r["pharmacy"] if find_rcp(p["dci"]) is not None]
    out["rcp"] = all(p["coverage"] == "rcp" for p in in_dataset)
    # A dose given from an RCP or a sheet cites a record of that drug.
    grounded = True
    for p in r["pharmacy"]:
        kind = {"rcp": "rcp", "fiche": "sheet"}.get(p["coverage"])
        if kind:
            stem = fold(p["dci"])[:6]
            texts = [
                fold((s.get("label") or "") + " " + (s.get("text") or "")[:300])
                for s in p["sources"]
                if s.get("kind") == kind
            ]
            grounded &= any(stem in t for t in texts)
    out["grounded"] = grounded
    return out


def main(argv: list[str]) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--only", help="comma-separated case numbers, e.g. 2,10")
    ap.add_argument("--save", type=Path)
    args = ap.parse_args(argv[1:])
    logging.disable(logging.INFO)

    expected = {
        k: v
        for k, v in json.loads((PATIENTS / "expected.json").read_text()).items()
        if not k.startswith("_")
    }
    if args.only:
        keep = {f"patient_{int(n):02d}.txt" for n in args.only.split(",")}
        expected = {k: v for k, v in expected.items() if k in keep}

    rows, raw = [], {}
    for name, exp in expected.items():
        start = time.perf_counter()
        try:
            r = run_consultation((PATIENTS / name).read_text(encoding="utf-8"))
        except Exception as e:  # noqa: BLE001 - one failing case should not hide the others
            print(f"{name}: ERROR {e}", flush=True)
            rows.append({"error": str(e)})
            continue
        raw[name] = r
        s = score(exp, r)
        rows.append(s)
        marks = " ".join(f"{k}={'✓' if v else '✗'}" for k, v in s.items())
        verdicts = ", ".join(
            f"{p['dci']}:{p['verdict']}/{p['coverage']}" for p in r["pharmacy"]
        )
        u = r.get("usage") or {}
        print(
            f"{name}: {marks}  {time.perf_counter() - start:.0f}s  "
            f"tokens: prompt max {u.get('prompt_max', 0)}, "
            f"out {u.get('completion_total', 0)} (reasoning {u.get('reasoning_total', 0)})"
            f"  pharmacy: {verdicts}",
            flush=True,
        )

    ok = [s for s in rows if "error" not in s]
    if raw:
        first = next(iter(raw.values()))
        usages = [r.get("usage") or {} for r in raw.values()]
        print(
            f"\nModel {first['model']} (reasoning effort: "
            f"{first.get('reasoning_effort') or 'default'}) · largest prompt "
            f"{max(u.get('prompt_max', 0) for u in usages)} tokens · mean output "
            f"{sum(u.get('completion_total', 0) for u in usages) // len(usages)} tokens/case"
        )
    print(
        "\nSummary:",
        "  ".join(
            f"{k} {sum(s.get(k, False) for s in ok)}/{sum(k in s for s in ok)}"
            for k in ("hit", "dci", "avoid", "traps", "gap", "rcp", "grounded", "extra")
        ),
        f"· errors {len(rows) - len(ok)}",
    )
    if args.save:
        args.save.write_text(json.dumps(raw, ensure_ascii=False, indent=2))
        print(f"Saved raw results to {args.save}")
    return 0 if len(ok) == len(rows) else 1


if __name__ == "__main__":
    raise SystemExit(main(sys.argv))
