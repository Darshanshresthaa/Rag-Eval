"""
Retriever evaluation: are the retrieved chunks relevant and complete?

Metrics: Contextual Recall + Contextual Precision (LLM judge = local Qwen).
"""

import os
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent

if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from dotenv import load_dotenv
from deepeval import evaluate
from deepeval.test_case import LLMTestCase
from deepeval.metrics import ContextualRecallMetric, ContextualPrecisionMetric
from deepeval.evaluate.configs import AsyncConfig

from Src.retriever import build_retriever
from testing_model.test1 import LocalOllamaDeepEvalModel
from Eval.harness import load_goldens, summarize_by_metric, print_summary

load_dotenv()

os.environ["DEEPEVAL_PER_ATTEMPT_TIMEOUT_SECONDS_OVERRIDE"] = "900"  # 15 minutes

GOLDEN_DATASET_PATH = PROJECT_ROOT / "goldens" / "retriever_goldens.json"
THRESHOLD = 0.7
MAX_CASES = 3


def run(rag=None, max_cases=MAX_CASES):
    """Run the retriever eval and return a summary for each metric.

    rag = a RAGPipeline. If given, we test the SAME retriever + reranker the app uses.
    If not given, we test the plain vector retriever.
    """
    judge = LocalOllamaDeepEvalModel()
    goldens = load_goldens(GOLDEN_DATASET_PATH)

    test_cases = []

    for data in goldens[:max_cases]:
        query = data["query"]
        print("Query:", query)

        # Get the retrieved text chunks
        if rag is not None:
            retrieved_content = rag.reranking.invoke(query)
        else:
            retrieved_content = []
            for doc, score in build_retriever(query):
                retrieved_content.append(doc.page_content)

        test_cases.append(
            LLMTestCase(
                input=query,
                expected_output=data["ideal_answer"],
                retrieval_context=retrieved_content,
                actual_output="(Generator not evaluated in this run)",
            )
        )

    metrics = [
        ContextualRecallMetric(
            threshold=THRESHOLD,
            model=judge,
            include_reason=False,
            async_mode=False,
        ),
        # ContextualPrecisionMetric(
        #     threshold=THRESHOLD,
        #     model=judge,
        #     include_reason=False,
        #     async_mode=False,
        # ),
    ]

    result = evaluate(
        test_cases=test_cases,
        metrics=metrics,
        async_config=AsyncConfig(run_async=False),
    )

    return summarize_by_metric(result)


if __name__ == "__main__":
    summary = run()
    print_summary("RETRIEVER EVAL", summary)
