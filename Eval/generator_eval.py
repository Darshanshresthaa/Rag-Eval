"""
Generator evaluation: does the LLM answer ONLY from the context it is given?

We give the generator the ideal (golden) context, so a bad score here means the
generator is at fault, not the retriever.

Metric: Faithfulness (LLM judge = local Qwen).
"""

import os
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent

if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from dotenv import load_dotenv
from deepeval import evaluate
from deepeval.metrics import FaithfulnessMetric
from deepeval.test_case import LLMTestCase
from deepeval.evaluate import AsyncConfig

from Src.generator import rag_generator_sync
from testing_model.test1 import LocalOllamaDeepEvalModel
from Eval.harness import load_goldens, summarize_by_metric, print_summary

load_dotenv()

os.environ["DEEPEVAL_PER_ATTEMPT_TIMEOUT_SECONDS_OVERRIDE"] = "900"  # 15 minutes

GOLDENSET_PATH = PROJECT_ROOT / "goldens" / "Faithfulness_goldenset.json"
THRESHOLD = 0.7
MAX_CASES = 10


def run(max_cases=MAX_CASES):
    """Run the generator eval and return a summary for each metric."""
    judge = LocalOllamaDeepEvalModel()
    goldens = load_goldens(GOLDENSET_PATH)

    test_cases = []

    for data in goldens[:max_cases]:
        query = data["question"]

        # ideal_context is ONE string, the generator wants a LIST of strings
        context = [data["ideal_context"]]

        answer = rag_generator_sync(query, context)

        test_cases.append(
            LLMTestCase(
                input=query,
                actual_output=answer,
                retrieval_context=context,
            )
        )

    metrics = [
        FaithfulnessMetric(
            threshold=THRESHOLD,
            model=judge,
            include_reason=False,
            async_mode=False,
        )
    ]

    result = evaluate(
        test_cases=test_cases,
        metrics=metrics,
        async_config=AsyncConfig(run_async=False),
    )

    return summarize_by_metric(result)


if __name__ == "__main__":
    summary = run()
    print_summary("GENERATOR EVAL", summary)
