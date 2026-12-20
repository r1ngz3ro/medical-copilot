"""Run the doctor step on every demo patient and score it against expected.json.

Usage:
    python -m scripts.eval_doctor                  # full step (extract, retrieve, consult)
    python -m scripts.eval_doctor --retrieval-only # extract + retrieve, no consult call
    python -m scripts.eval_doctor --save out.json  # also keep the raw results

Checks per case:
  hit      every expected guideline page is among the retrieved excerpts
  dci      every expected drug appears in medication_requests (alternatives: a|b)
  avoid    no forbidden drug is requested (unless its line is "à éviter")
  traps    each must_mention group has a keyword in the consult text
"""

from __future__ import annotations

import argparse
import json
import logging
import sys
import time
from pathlib import Path

from core.doctor import consult as doctor
from core.text import fold

ROOT = Path(__file__).resolve().parents[1]
PATIENTS = ROOT / "demo" / "patients"


def any_in(alternatives: str, haystack: str) -> bool:
    return any(fold(a) in haystack for a in alternatives.split("|"))


def score(expected: dict, r: dict, retrieval_only: bool) -> dict:
    anchors = {s["anchor"] for s in r["sources"]}
    out = {"hit": all(a in anchors for a in expected["expected_anchors"])}
    out["missing_pages"] = [a for a in expected["expected_anchors"] if a not in anchors]
    if retrieval_only:
        return out
    requested = [m for m in r["medication_requests"] if m["line"] != "à éviter"]
    dcis = fold(" ".join(m["dci"] for m in requested))
    out["dci"] = all(any_in(e, dcis) for e in expected.get("expected_dci", []))
    out["avoid"] = not any(any_in(f, dcis) for f in expected.get("forbidden_dci", []))
    text = fold(
        json.dumps(
            {
                k: r[k]
                for k in (
                    "assessment",
                    "red_flags_checked",
                    "management",
                    "medication_requests",
                    "missing_info",
                )
            },
            ensure_ascii=False,
        )
    )
    out["traps"] = all(
        any(fold(k) in text for k in group)
        for group in expected.get("must_mention", [])
    )
    return out


def main(argv: list[str]) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--retrieval-only", action="store_true")
    ap.add_argument("--only", help="comma-separated case numbers, e.g. 2,9")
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
        text = (PATIENTS / name).read_text(encoding="utf-8")
        start = time.perf_counter()
        try:
            if args.retrieval_only:
                doctor.new_llm_session()
                case = doctor.extract_case(text)
                queries, chunks = doctor.retrieve_guidelines(case)
                r = {
                    "case": case,
                    "queries": queries,
                    "sources": doctor.source_list(chunks),
                }
            else:
                r = doctor.run_doctor(text)
        except (
            Exception
        ) as e:  # keep going: one failing case should not hide the others
            print(f"{name}: ERROR {e}")
            rows.append((name, {"error": str(e)}, 0))
            continue
        raw[name] = r
        s = score(exp, r, args.retrieval_only)
        ms = int((time.perf_counter() - start) * 1000)
        rows.append((name, s, ms))
        marks = " ".join(
            f"{k}={'✓' if v else '✗'}" for k, v in s.items() if isinstance(v, bool)
        )
        extra = f"  missing: {s['missing_pages']}" if s["missing_pages"] else ""
        meds = (
            ""
            if args.retrieval_only
            else "  meds: "
            + ", ".join(
                f"{m['dci']}{'(éviter)' if m['line'] == 'à éviter' else ''}"
                for m in r["medication_requests"]
            )
        )
        print(f"{name}: {marks}  {ms / 1000:.1f}s{meds}{extra}", flush=True)

    ok = [s for _, s, _ in rows if "error" not in s]
    print("\nSummary:", end=" ")
    for key in ("hit", "dci", "avoid", "traps"):
        if ok and key in ok[0]:
            print(f"{key} {sum(s[key] for s in ok)}/{len(rows)}", end="  ")
    times = [ms for _, s, ms in rows if "error" not in s]
    if times:
        print(f"· mean {sum(times) / len(times) / 1000:.1f}s per case")
    if args.save:
        args.save.write_text(json.dumps(raw, ensure_ascii=False, indent=2))
        print(f"Saved raw results to {args.save}")
    return 0 if ok and len(ok) == len(rows) else 1


if __name__ == "__main__":
    raise SystemExit(main(sys.argv))
