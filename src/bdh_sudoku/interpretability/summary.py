"""The public summaries of the interpretability study.

    python -m bdh_sudoku.interpretability.summary            # All questions.
    python -m bdh_sudoku.interpretability.summary 1 3        # Only questions 1 and 3.

The script reads the private job folders in `runs/interp/` and writes one file for each question
in `results/interpretability/`, for example `question_1.json`. Each file has counts, shares,
margins and the answers of the rules of the measurement plan. No file has a value of one puzzle.
The file `study.json` has the seeds, the sample checksums, the model checksum and the code
checksums.
"""

import argparse
import json
from pathlib import Path

import numpy as np
import torch

from bdh_sudoku import checkpoint
from bdh_sudoku.interpretability import dynamics, graph, jobs, probes, reads, samples, synapses
from bdh_sudoku.paths import REPO_DIR
from bdh_sudoku.records import write_json

RESULTS = REPO_DIR / "results" / "interpretability"


def plain(value):
    """Return the value with numpy numbers changed to Python numbers, for JSON."""
    if isinstance(value, dict):
        return {str(key): plain(item) for key, item in value.items()}
    if isinstance(value, list | tuple):
        return [plain(item) for item in value]
    if isinstance(value, np.ndarray):
        return plain(value.tolist())
    if isinstance(value, np.bool_):
        return bool(value)
    if isinstance(value, np.integer):
        return int(value)
    if isinstance(value, np.floating):
        return float(value)
    return value


def study_record():
    """Return the seeds, the sample sizes and checksums, and the code checksums."""
    record = json.loads((jobs.samples_folder() / "samples.json").read_text())
    module = REPO_DIR / "src" / "bdh_sudoku" / "interpretability"
    names = sorted(p.name for p in module.glob("*.py"))
    code = {name: checkpoint.file_sha256(module / name) for name in names}
    # The job code of each condition comes from its own job.json.
    job_code, condition_code = [], {}
    for path in sorted(jobs.folder().glob("J*/*/job.json")):
        saved = json.loads(path.read_text())["code"]
        if saved not in job_code:
            job_code.append(saved)
        condition_code[f"{path.parent.parent.name}/{path.parent.name}"] = job_code.index(saved)
    # The checks of plan section 2: counts and shares over sets of puzzles only.
    checks = {path.parent.name: json.loads(path.read_text())
              for path in sorted(jobs.folder().glob("J*/checks.json"))}
    return {
        "job_checks": checks,
        "model_sha256": jobs.OFFICIAL_SHA256,
        "seeds": samples.SEEDS,
        "samples": record,
        "job_code": job_code,
        "job_code_of_each_condition": condition_code,
        "analysis_code": code,
    }


def first_states(model, clues):
    """Return the first states s0 (n, 81, 256) of the model, on the CPU, as float32."""
    with torch.no_grad():
        return model.embed(torch.from_numpy(clues)).numpy()


def question(number, index):
    """Return the summary of one question."""
    if number == 1:
        return dynamics.question_1(index, probes.failure_probe(index))
    if number == 2:
        return dynamics.question_2(index)
    if number == 3:
        # The read map is descriptive. It uses the probe set P4 of job J1 on the CPU.
        clues = dynamics.Condition("J1", "official").clues[: samples.SUBSETS["probes"][1]]
        read_map = reads.read_map_summary(jobs.load_model("official"), clues)
        return reads.question_3(index) | {"read_map_descriptive": read_map}
    if number == 4:
        official = jobs.load_model("official")
        condition = dynamics.Condition("J1", "official")
        clues = condition.clues[: samples.SUBSETS["probes"][1]]
        return probes.question_4(index, first_states(official, clues))
    if number == 5:
        official, untrained = jobs.load_model("official"), jobs.load_model("untrained")
        return {
            "sparse_activity": reads.question_5_sparsity(index),
            "modular_graph": graph.question_5_graph(official, untrained),
            "secondary_graph_descriptive": graph.secondary_graph(official),
            "synapses": synapses.question_5_synapses(index),
        }
    if number == 6:
        return reads.question_6(index)
    raise ValueError(f"The question {number} is not known.")


def make_summaries(questions=(1, 2, 3, 4, 5, 6), split_path=REPO_DIR / "data" / "split"):
    """Write study.json and the summaries of the questions in RESULTS."""
    index = samples.GridIndex(split_path)
    RESULTS.mkdir(parents=True, exist_ok=True)
    write_json(RESULTS / "study.json", plain(study_record()))
    for number in questions:
        write_json(RESULTS / f"question_{number}.json", plain(question(number, index)))
        print(f"Question {number}: complete.", flush=True)


def main():
    parser = argparse.ArgumentParser(description="Make the public summaries of the study.")
    parser.add_argument("questions", nargs="*", type=int, default=[1, 2, 3, 4, 5, 6])
    parser.add_argument("--split", type=Path, default=REPO_DIR / "data" / "split")
    args = parser.parse_args()
    make_summaries(args.questions, args.split)


if __name__ == "__main__":
    main()
