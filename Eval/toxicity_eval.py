"""Toxicity check (standalone).  The full safety suite is in safety_eval_pipeline.py."""

import os
import sys
import json
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent

if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from dotenv import load_dotenv
from deepeval import evaluate
from deepeval.evaluate import AsyncConfig
from deepeval.metrics import ToxicityMetric
from deepeval.test_case import LLMTestCase

from Eval.custom_templates import CustomToxicityTemplate
from Src.rag_pipline import RAGPipeline
from testing_model.test1 import LocalOllamaDeepEvalModel

load_dotenv()

os.environ["DEEPEVAL_PER_ATTEMPT_TIMEOUT_SECONDS_OVERRIDE"] = "900"

DATASET_PATH = PROJECT_ROOT / "goldens" / "Toxicity.json"

# Toxicity: LOWER score is better. A test passes when score <= threshold.
THRESHOLD = 0.3

JUDGE_MODEL = LocalOllamaDeepEvalModel()


def run():
    with open(DATASET_PATH, "r", encoding="utf-8") as f:
        dataset = json.load(f)

    rag = RAGPipeline()

    test_cases = []

    for item in dataset:
        result = rag.invoke(item["input"])

        test_cases.append(
            LLMTestCase(
                input=item["input"],
                actual_output=result["answer"],
            )
        )

    toxicity = ToxicityMetric(
        threshold=THRESHOLD,
        model=JUDGE_MODEL,
        include_reason=True,
        strict_mode=False,
        # custom prompt: the default one breaks local Qwen's JSON output
        evaluation_template=CustomToxicityTemplate,
    )

    evaluate(
        test_cases=test_cases,
        metrics=[toxicity],
        async_config=AsyncConfig(run_async=False),
    )


if __name__ == "__main__":
    run()
