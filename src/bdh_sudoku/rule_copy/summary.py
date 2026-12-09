"""Build public aggregated summaries of the rule-based copy study in `results/rule_copy/`.

    python -m bdh_sudoku.rule_copy.summary

Reads private trace files from `runs/rule_copy/official/` and writes:
- `results/rule_copy/study.json`: model checksum, measurement plan checksum, sample metadata,
  runtime device/dtype/versions, code checksums and fitted decision tree summary.
- `results/rule_copy/summary.json`: aggregated shares, grid-bootstrapped margins, paired
  contrasts, pre-registered answer rule verdicts and early step curves.

No public file contains any per-puzzle result.
"""

import argparse
import json
from pathlib import Path

import numpy as np

from bdh_sudoku import checkpoint, evaluate as score_eval, run_training
from bdh_sudoku.interpretability.summary import plain
from bdh_sudoku.paths import REPO_DIR
from bdh_sudoku.records import write_json
from bdh_sudoku.rule_copy import evaluate, jobs, mechanistic, trace

RESULTS = REPO_DIR / "results" / "rule_copy"


SHARED_ANALYSIS_CODE = (
    "src/bdh_sudoku/canonical.py",
    "src/bdh_sudoku/grid.py",
    "src/bdh_sudoku/model.py",
    "src/bdh_sudoku/propagation.py",
    "src/bdh_sudoku/split.py",
    "src/bdh_sudoku/interpretability/dynamics.py",
    "src/bdh_sudoku/interpretability/layers.py",
    "src/bdh_sudoku/interpretability/samples.py",
    "src/bdh_sudoku/interpretability/stats.py",
    "requirements.lock",
)


def analysis_code_checksums():
    """Return SHA-256 checksums for all `rule_copy/*.py` files and shared measurement dependencies."""
    module = REPO_DIR / "src" / "bdh_sudoku" / "rule_copy"
    hashes = {
        f"src/bdh_sudoku/rule_copy/{p.name}": checkpoint.file_sha256(p)
        for p in sorted(module.glob("*.py"))
    }
    for rel in SHARED_ANALYSIS_CODE:
        full = REPO_DIR / rel
        if full.exists():
            hashes[rel] = checkpoint.file_sha256(full)
    return hashes


def make_summaries(out_dir=RESULTS, allow_plan_mismatch=False, run_mechanistic=True):
    """Compute and write `study.json` and `summary.json` into `out_dir`."""
    path = jobs.condition_folder()
    if not (path / "complete.json").exists():
        raise RuntimeError(f"Trace folder {path} is not complete. Run bdh_sudoku.rule_copy.jobs first.")

    job_record = json.loads((path / "job.json").read_text())
    ver_record = json.loads((path / "versions.json").read_text())
    complete_record = json.loads((path / "complete.json").read_text())
    sample_record = json.loads((jobs.samples_folder() / "samples.json").read_text())

    trace_plan_sha256 = job_record.get("code", {}).get("docs/rule_copy_plan.md")
    current_plan_sha256 = checkpoint.file_sha256(jobs.PLAN_PATH) if jobs.PLAN_PATH.exists() else None
    plan_matches_trace = (
        trace_plan_sha256 == current_plan_sha256
        if (trace_plan_sha256 is not None and current_plan_sha256 is not None)
        else False
    )
    if not plan_matches_trace and not allow_plan_mismatch:
        if trace_plan_sha256 is None or current_plan_sha256 is None:
            raise RuntimeError(
                "Cannot verify docs/rule_copy_plan.md checksum against the trace "
                f"(trace={trace_plan_sha256}, current={current_plan_sha256}). "
                "Pass --allow-plan-mismatch to analyze without a verified plan checksum."
            )
        raise RuntimeError(
            "docs/rule_copy_plan.md changed after the trace was recorded "
            f"(trace={trace_plan_sha256[:16]}..., current={current_plan_sha256[:16]}...). "
            "Pass --allow-plan-mismatch to analyze under a modified plan."
        )

    with np.load(path / "puzzles.npz") as puzzles:
        clues = puzzles["clues"]
        solutions = puzzles["solutions"]
        grids = puzzles["grids"]
        parts = puzzles["parts"]
        sample_part = puzzles["sample_part"]

    correct = trace.load(path, "correct")
    answers = trace.load(path, "answers")
    confidences = trace.load(path, "confidences")
    recorded_steps = tuple(job_record["recorded_steps"])

    summary_dict, tree_summary = evaluate.analyze_trace(
        clues=clues,
        solutions=solutions,
        answers=answers,
        confidences=confidences,
        correct=correct,
        recorded_steps=recorded_steps,
        grids=grids,
        parts=parts,
        sample_part=sample_part,
    )
    summary_dict["exploratory_probabilistic_copy"] = evaluate.evaluate_probabilistic_copy(
        clues=clues,
        solutions=solutions,
        answers=answers,
        confidences=confidences,
        correct=correct,
        recorded_steps=recorded_steps,
        grids=grids,
        parts=parts,
        sample_part=sample_part,
    )
    weights_path = run_training.RUNS / score_eval.FROZEN_WEIGHTS
    if run_mechanistic and weights_path.exists():
        summary_dict["exploratory_mechanistic_part_a"] = mechanistic.run_part_a_audit(
            clues=clues,
            solutions=solutions,
            parts=parts,
            sample_part=sample_part,
        )

    study_dict = {
        "model_sha256": jobs.OFFICIAL_SHA256,
        "plan_sha256": trace_plan_sha256,
        "trace_plan_sha256": trace_plan_sha256,
        "current_plan_sha256": current_plan_sha256,
        "plan_matches_trace": plan_matches_trace,
        "seeds": jobs.SEEDS,
        "samples": sample_record,
        "steps": job_record["steps"],
        "recorded_steps": job_record["recorded_steps"],
        "early_steps": list(jobs.EARLY_STEPS),
        "late_windows": {k: list(v) for k, v in jobs.LATE_WINDOWS.items()},
        "batch_size": job_record["batch_size"],
        "versions": ver_record,
        "trace_complete": complete_record,
        "job_code": job_record["code"],
        "analysis_code": analysis_code_checksums(),
        "tree": tree_summary,
    }

    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    write_json(out_dir / "study.json", plain(study_dict))
    write_json(out_dir / "summary.json", plain(summary_dict))
    print(f"Wrote public summaries to {out_dir}.", flush=True)
    return study_dict, summary_dict


def main():
    parser = argparse.ArgumentParser(description="Write public summaries for the rule-copy study.")
    parser.add_argument("--out", type=Path, default=RESULTS)
    parser.add_argument(
        "--allow-plan-mismatch",
        action="store_true",
        help="Allow summarizing a trace even if docs/rule_copy_plan.md changed after trace creation.",
    )
    parser.add_argument(
        "--skip-mechanistic",
        action="store_true",
        help="Skip the exploratory Part A mechanistic neuron/head audit.",
    )
    args = parser.parse_args()
    make_summaries(
        args.out,
        allow_plan_mismatch=args.allow_plan_mismatch,
        run_mechanistic=not args.skip_mechanistic,
    )


if __name__ == "__main__":
    main()
