# evals/harness.py
"""
Shared harness for the eval suite.

The eval files each run their own DeepEval evaluation and return results; this
module holds the two pieces they all share:

  load_goldens(path)          -- read a golden JSON file
  summarize_by_metric(result) -- turn a DeepEval EvaluationResult into a
                                 PER-METRIC summary (pass rate + score stats)

Why per-metric and not pooled: a single eval file often runs several metrics at
once (correctness + completeness + style; the RAG triad; faithfulness +
relevancy). Pooling them into one number would let a regression in ONE metric
hide behind the others. summarize_by_metric keeps each metric separate, which is
exactly what the regression suite compares against the baseline.

The extractor is defensive across DeepEval versions: test results may live on
`.test_results` (or be a bare list), and per-test metrics on `.metrics_data`
(newer) or `.metrics` (older). It keys pass/fail off each metric's own `success`
flag, so it stays correct whether higher or lower score is "good".
"""

# It does 3 main things:

# Golden JSON
#     ↓
# load_goldens()
#     ↓
# DeepEval runs your tests
#     ↓
# EvaluationResult
#     ↓
# summarize_by_metric()
#     ↓
# Separate summary for each metric
#     ↓
# print_summary()

# The important idea is: it does NOT perform the actual evaluation itself. DeepEval does that. This code takes DeepEval's results and makes them easier to use for your regression testing.


# Note :
"""
This Help to send same data to differnt eval and make structured organized outputp"""
import json

def load_goldens(path):
    with open(path) as f:
        return json.load(f)



def summarize_results(result):
    test_results = getattr(result, "test_results", None)

    if test_results is None:
        if isinstance(result, list):
            test_results = result
        else:
            test_results = []

    buckets = {}

    # Step 1: Collect scores and pass counts for each metric
    for test in test_results:
        metrics = getattr(test, "metrics_data", None)

        if metrics is None:
            metrics = getattr(test, "metrics", None)

        if not metrics:
            continue

        for metric in metrics:
            name = getattr(metric, "name", "unknown")

            if name not in buckets:
                buckets[name] = {
                    "scores": [],
                    "passed": 0,
                    "total": 0
                }

            buckets[name]["total"] += 1

            score = getattr(metric, "score", None)

            if score is not None:
                buckets[name]["scores"].append(score)

            if getattr(metric, "success", False):
                buckets[name]["passed"] += 1

    # Step 2: Calculate the summary for each metric
    summary = {}

    for name, data in buckets.items():
        scores = data["scores"]

        if len(scores) > 0:
            avg_score = sum(scores) / len(scores)
            min_score = min(scores)
            max_score = max(scores)
        else:
            avg_score = float("nan")
            min_score = float("nan")
            max_score = float("nan")

        if data["total"] > 0:
            pass_rate = (data["passed"] / data["total"]) * 100
        else:
            pass_rate = 0.0

        summary[name] = {
            "n": data["total"],
            "pass_rate": pass_rate,
            "avg_score": avg_score,
            "min_score": min_score,
            "max_score": max_score
        }

    return summary


def print_summary(title, summary):
    """Readable per-metric recap, printed under DeepEval's own report when a file
    is run directly."""
    print("\n" + "=" * 60)
    print(f"{title}  (per-metric summary)")
    print("=" * 60)
    for name, s in summary.items():
        avg = f"{s['avg_score']:.2f}" if s["avg_score"] == s["avg_score"] else "nan"   # nan != nan
        print(f"  {name:<26} pass_rate={s['pass_rate']:5.0f}%  avg={avg}  n={s['n']}")
    print("=" * 60)