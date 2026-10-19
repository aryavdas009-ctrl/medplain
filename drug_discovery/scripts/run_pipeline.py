#!/usr/bin/env python
"""Command-line, reproducible pipeline run.

Examples:
    python scripts/run_pipeline.py --disease EFO_0006890
    python scripts/run_pipeline.py --disease MONDO_0005348 --targets TGFBR1,LOXL2 --snapshot
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from discovery.evaluation import evaluate_rankings  # noqa: E402
from discovery.logging_setup import setup_logging  # noqa: E402
from discovery.pipeline import DiscoveryPipeline, save_run, snapshot_path  # noqa: E402
from discovery.ranking import score  # noqa: E402


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--disease", required=True, help="EFO/MONDO disease ID, e.g. EFO_0006890")
    ap.add_argument("--targets", default="", help="extra comma-separated gene symbols (hypotheses)")
    ap.add_argument("--max-targets", type=int, default=None)
    ap.add_argument("--shortlist", type=int, default=60, help="molecules kept per target")
    ap.add_argument("--no-bindingdb", action="store_true")
    ap.add_argument("--snapshot", action="store_true", help="also write the bundled offline snapshot")
    args = ap.parse_args()

    setup_logging()
    pipe = DiscoveryPipeline()
    res = pipe.run(args.disease, [s for s in args.targets.split(",") if s.strip()], args.max_targets,
                   args.shortlist, use_bindingdb=not args.no_bindingdb)
    out = save_run(res)
    if args.snapshot:
        res.save(snapshot_path(args.disease))
        print(f"Snapshot written to {snapshot_path(args.disease)}")
    ranked = score(res.candidates) if not res.candidates.empty else res.candidates
    print(f"\n{res.disease['name']} ({res.disease['id']}): {len(res.targets)} targets, "
          f"{len(res.activities)} validated activities, {len(res.excluded)} excluded, {len(ranked)} candidates")
    for w in res.warnings:
        print("WARNING:", w)
    if not ranked.empty:
        cols = ["rank", "display_name", "target_symbol", "median_pchembl", "n_documents", "max_phase",
                "score", "score_lo", "score_hi", "confidence"]
        print(ranked[cols].head(20).to_string(index=False))
        ev = evaluate_rankings(res.candidates, res.clinical_candidates)
        print("\nRanking evaluation vs. clinical candidates for this condition:")
        print(ev["summary"])
        if not ev["table"].empty:
            print(ev["table"].to_string(index=False))
    print(f"\nRun saved to {out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
