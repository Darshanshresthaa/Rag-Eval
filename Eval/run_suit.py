# Eval/run_suit.py
"""
run_suit.py -- the orchestrator.

Runs the FULL eval suite (quality + safety + operational) against ONE pipeline,
flattens every metric into a dotted id, stamps run metadata, and writes a
snapshot JSON. That snapshot is what compare.py compares.

Key idea: build the pipeline ONCE and give it to every eval, so the whole
snapshot measures a single pipeline.

    python Eval/run_suit.py                     -> baselines/candidate.json
    python Eval/run_suit.py --baseline          -> baselines/baseline.json
    python Eval/run_suit.py --out path.json     -> custom output path
    python Eval/run_suit.py --label "k=10 + reranker"   (describe the change)
    python Eval/run_suit.py --quiet             -> less printing
"""

import argparse
import hashlib
import json
import os
import re
import subprocess
import sys
import time
from datetime import datetime, timezone
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent

if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from dotenv import load_dotenv

from Src.rag_pipline import RAGPipeline

from Eval import retriever_eval
from Eval import generator_eval
from Eval import eval_rag_pipline
from Eval import correctness_eval
from Eval import safety_eval_pipeline
from Eval import operational_eval_pipeline
from Eval.metric_registry import rule_for

load_dotenv()


# ============================================================
# 1. CONFIG
# ============================================================

# Initial result store at BAseline
BASELINE_PATH  = PROJECT_ROOT / "baselines" / "baseline.json"

# Other tun result store at candiate
CANDIDATE_PATH = PROJECT_ROOT / "baselines" / "candidate.json"

# so we can compare 2 result


# ============================================================
# 2. FLATTENING  (every eval -> dotted metric ids)
# ============================================================
# Quality evals return NESTED {metric_name: {stat: val}}.
# Safety / ops return ALREADY-FLAT {"sub.stat": val}.
# Both become ids like:
#   retriever.contextual_recall.avg_score
#   safety.scope.avg_score
#   ops.latency.e2e_p95_ms
def _slug(name):
    # "Correctness [GEval]" -> "correctness_geval"
    return re.sub(r"[^a-z0-9]+", "_", name.lower()).strip("_")


def flatten_nested(namespace, summary):
    """{metric: {stat: val}} -> {'namespace.metric_slug.stat': val}."""
    out = {}
    for metric, stats in summary.items():
        slug = _slug(metric)
        for stat, val in stats.items():
            out[f"{namespace}.{slug}.{stat}"] = val
    return out


def prefix_flat(namespace, flat):
    """{'sub.stat': val} -> {'namespace.sub.stat': val}."""
    return {f"{namespace}.{key}": val for key, val in flat.items()}


# ============================================================
# 3. RUN METADATA  (what produced these numbers)
# ============================================================
def _git_sha():
    try:
        return subprocess.check_output(
            ["git", "rev-parse", "--short", "HEAD"], text=True,
            stderr=subprocess.DEVNULL, cwd=PROJECT_ROOT,
        ).strip()
    except Exception:
        return "unknown"


def _prompt_hash():
    # Hash the generator prompt so a silent prompt edit shows up as a new hash.
    try:
        from Src.generator import prompt
        return hashlib.sha256(str(prompt).encode()).hexdigest()[:12]
    except Exception:
        return "unknown"


def build_metadata(label):
    return {
        "created_at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "git_sha": _git_sha(),
        "prompt_hash": _prompt_hash(),
        "label": label,   # human note: what change this snapshot represents
    }


# ============================================================
# 4. THE SUITE
# ============================================================
def run_suite(label="", quiet=False, full=False):
    """Build one pipeline, run every eval against it, return a snapshot dict."""
    verbose = not quiet
    t_start = time.perf_counter()

    # --- build ONCE, use everywhere ---
    print("Building pipeline (once)...")
    rag = RAGPipeline()

    metrics = {}

    # --- QUALITY ---
    print("\n[1/6] retriever eval...")
    metrics.update(flatten_nested("retriever", retriever_eval.run(rag)))

    print("\n[2/6] generator eval...")
    metrics.update(flatten_nested("generator", generator_eval.run()))

    print("\n[3/6] pipeline eval...")
    metrics.update(flatten_nested("pipeline", eval_rag_pipline.run(rag)))

    print("\n[4/6] application quality eval...")
    metrics.update(flatten_nested("application", correctness_eval.run(rag)))

    # --- SAFETY ---
    print("\n[5/6] safety evals...")
    metrics.update(prefix_flat("safety", safety_eval_pipeline.run_safety(rag, verbose=verbose)))

    # --- OPERATIONAL ---
    print("\n[6/6] operational evals...")
    metrics.update(prefix_flat("ops", operational_eval_pipeline.run_ops(rag, verbose=verbose)))

    elapsed = time.perf_counter() - t_start

    # Keep only the metrics that drive a decision (gates + guardrails),
    # unless --full was given.
    
    if not full:
        filtered_metrics = {}

        for mid, value in metrics.items():
            rule = rule_for(mid)


                # remove info cause info doesnt determine pass or fail in our case
            if rule["kind"] != "info":
                filtered_metrics[mid] = value

        metrics = filtered_metrics

    snapshot = {
        "metadata": {
            **build_metadata(label),
            "suite_seconds": round(elapsed, 1),
            "full": full,
            "n_metrics": len(metrics),
        },
        "metrics": metrics,
    }
    return snapshot


# ============================================================
# 5. WRITE + REPORT
# ============================================================
def write_snapshot(snapshot, path):
    path = Path(path)
    os.makedirs(path.parent, exist_ok=True)
    with open(path, "w") as f:
        json.dump(snapshot, f, indent=2, sort_keys=True)
    return path


def print_snapshot(snapshot):
    meta = snapshot["metadata"]
    metrics = snapshot["metrics"]
    print("\n" + "=" * 74)
    print("SNAPSHOT")
    print("=" * 74)
    print(f"label       : {meta.get('label') or '(none)'}")
    print(f"created_at  : {meta['created_at']}")
    print(f"git_sha     : {meta['git_sha']}    prompt_hash: {meta['prompt_hash']}")
    print(f"suite_time  : {meta['suite_seconds']}s     metrics: {len(metrics)}")
    print("-" * 74)
    for key in sorted(metrics):
        val = metrics[key]
        shown = f"{val:.4f}" if isinstance(val, float) else str(val)
        print(f"  {key:<44} {shown}")
    print("=" * 74)


# ============================================================
# 6. ENTRYPOINT
# ============================================================
def main():
    parser = argparse.ArgumentParser(description="Run the full eval suite and write a snapshot.")
    parser.add_argument("--baseline", action="store_true",
                        help=f"write to {BASELINE_PATH} (bless this run as the baseline)")
    parser.add_argument("--out", default=None, help="custom output path")
    parser.add_argument("--label", default="", help="describe the change this snapshot represents")
    parser.add_argument("--quiet", action="store_true", help="suppress per-eval chatter")
    parser.add_argument("--full", action="store_true",
                        help="also write info metrics (avg/min/max/n, secondary latency/cost)")
    args = parser.parse_args()

    out = args.out or (BASELINE_PATH if args.baseline else CANDIDATE_PATH)

    snapshot = run_suite(label=args.label, quiet=args.quiet, full=args.full)
    print_snapshot(snapshot)
    path = write_snapshot(snapshot, out)
    print(f"\nwrote snapshot -> {path}")


if __name__ == "__main__":
    main()
