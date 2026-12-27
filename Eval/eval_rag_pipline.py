"""
Pipeline evaluation: retrieval + reranking + generation, all together.

Metric: Contextual Relevancy (LLM judge = local Qwen).
Faithfulness and Answer Relevancy are in the list below, switched off for now.
"""

import os
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent

if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from dotenv import load_dotenv
from deepeval import evaluate
from deepeval.evaluate import AsyncConfig
from deepeval.test_case import LLMTestCase
from deepeval.metrics import (
    FaithfulnessMetric,
    AnswerRelevancyMetric,
    ContextualRelevancyMetric,
)

from Eval.contextual_relevence import CustomTemplate
from Eval.harness import load_goldens, summarize_by_metric, print_summary
from Src.rag_pipline import RAGPipeline
from testing_model.test1 import LocalOllamaDeepEvalModel

load_dotenv()

os.environ["DEEPEVAL_PER_ATTEMPT_TIMEOUT_SECONDS_OVERRIDE"] = "900"  # 15 minutes

GOLDEN_DATASET = PROJECT_ROOT / "goldens" / "Faithfulness_goldenset.json"
THRESHOLD = 0.7
MAX_CASES = 5


def build_metrics(judge):
    # Custom template: the default prompt makes local Qwen return broken JSON.
    contextual_relevancy = ContextualRelevancyMetric(
        model=judge,
        threshold=THRESHOLD,
        async_mode=False,
        include_reason=False,
        evaluation_template=CustomTemplate,
    )

    # To switch on the other two, remove the # signs:
    # answer_relevancy = AnswerRelevancyMetric(
    #     model=judge, threshold=THRESHOLD, async_mode=False, include_reason=False
    # )
    # faithfulness = FaithfulnessMetric(
    #     model=judge, threshold=THRESHOLD, async_mode=False, include_reason=False
    # )

    return [
        contextual_relevancy,
        # answer_relevancy,
        # faithfulness,
    ]


def run(rag=None, max_cases=MAX_CASES):
    """Run the pipeline eval and return a summary for each metric."""
    rag = rag or RAGPipeline()
    judge = LocalOllamaDeepEvalModel()
    goldens = load_goldens(GOLDEN_DATASET)

    test_cases = []

    for index, case in enumerate(goldens[:max_cases], start=1):
        question = case["question"]
        print(f"[{index}/{max_cases}] {question}")

        result = rag.invoke(question)

        test_cases.append(
            LLMTestCase(
                input=question,
                actual_output=result["answer"],
                retrieval_context=result["retrieval_context"],
            )
        )

    result = evaluate(
        test_cases=test_cases,
        metrics=build_metrics(judge),
        async_config=AsyncConfig(run_async=False),
    )

    return summarize_by_metric(result)


if __name__ == "__main__":
    summary = run()
    print_summary("PIPELINE EVAL", summary)
