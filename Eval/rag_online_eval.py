import time
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent

if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from dotenv import load_dotenv
from langsmith import Client

from deepeval.test_case import LLMTestCase
from deepeval.metrics import (
    FaithfulnessMetric,
    AnswerRelevancyMetric,
    ContextualRelevancyMetric,
)

from testing_model.test1 import LocalOllamaDeepEvalModel

load_dotenv()

PROJECT_NAME = "Rag_eval"
JUDGE_MODEL = LocalOllamaDeepEvalModel()

THRESHOLD = 0.7
SAMPLE_RATE = 0.3
POLL_SECONDS = 60

client = Client()


def sample_rate(run):
    """Select approximately 30% of runs for evaluation."""

    value = hash(str(run.id)) % 100

    return value < SAMPLE_RATE * 100


def existing_keys(run):
    """Get feedback keys already recorded for this run."""

    feedback_list = client.list_feedback(run_ids=[run.id])

    existing_values = set()

    for row in feedback_list:
        existing_values.add(row.key)

    return existing_values


def score_recent_traces():

    runs = client.list_runs(
        project_name=PROJECT_NAME,
        is_root=True,
        run_type="chain",
    )

    for run in runs:

        # Step 1: Select runs for evaluation
        if not sample_rate(run):
            continue

        # Step 2: Extract inputs and outputs
        inputs = run.inputs or {}
        outputs = run.outputs or {}

        answer = outputs.get("answer")
        context = (
            outputs.get("retrieval_context")
            or outputs.get("context")
        )
        query = inputs.get("query", "")

        if not query or not answer:
            continue

        # Step 3: Find previously evaluated metrics
        already_exist = existing_keys(run)

        # Step 4: Define evaluation jobs
        judge_metrics = [
            (
                "faithfulness",
                FaithfulnessMetric(
                    threshold=THRESHOLD,
                    model=JUDGE_MODEL,
                    include_reason=True,
                    async_mode=False,
                ),
                {
                    "input": query,
                    "actual_output": answer,
                    "retrieval_context": context,
                },
            ),
            (
                "answer_relevancy",
                AnswerRelevancyMetric(
                    threshold=THRESHOLD,
                    model=JUDGE_MODEL,
                    include_reason=True,
                    async_mode=False,
                ),
                {
                    "input": query,
                    "actual_output": answer,
                },
            ),
            (
                "contextual_relevancy",
                ContextualRelevancyMetric(
                    threshold=THRESHOLD,
                    model=JUDGE_MODEL,
                    include_reason=True,
                    async_mode=False,
                ),
                {
                    "input": query,
                    "actual_output": answer,
                    "retrieval_context": context,
                },
            ),
        ]

        # Step 5: Evaluate each missing metric
        for key, metric, input_set in judge_metrics:

            if key in already_exist:
                continue

            # These two metrics require retrieval context.
            if key in ("faithfulness", "contextual_relevancy"):
                if not context:
                    continue

            try:
                test_case = LLMTestCase(**input_set)

                # Evaluate one test case
                metric.measure(test_case)

                score = metric.score
                reason = metric.reason

                # Save the evaluation result to LangSmith
                client.create_feedback(
                    run_id=run.id,
                    key=key,
                    score=score,
                    comment=reason,
                )

                print(
                    f"Run: {run.id} | "
                    f"Metric: {key} | "
                    f"Score: {score}"
                )

            except Exception as ex:
                print(
                    f"Evaluation failed | "
                    f"Run: {run.id} | "
                    f"Metric: {key} | "
                    f"Error: {ex}"
                )


if __name__ == "__main__":

    while True:
        try:
            score_recent_traces()

        except Exception as ex:
            print(f"Evaluation worker error: {ex}")

        time.sleep(POLL_SECONDS)