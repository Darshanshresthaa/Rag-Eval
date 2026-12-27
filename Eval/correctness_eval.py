"""
Application-quality evaluation of the final answer:
Correctness, Completeness, Grammar and Style (GEval, judge = local Qwen).

NOTE: DeepEval divides a GEval rubric score by 10. So the rubric below uses
the 0-10 scale. (With a 1-5 scale, a perfect "5" would become 0.5 and FAIL a
0.6 threshold.)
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
from deepeval.metrics import GEval
from deepeval.metrics.g_eval import Rubric
from deepeval.test_case import LLMTestCase, SingleTurnParams

from Eval.harness import load_goldens, summarize_by_metric, print_summary
from Src.rag_pipline import RAGPipeline
from testing_model.test1 import LocalOllamaDeepEvalModel

load_dotenv()

os.environ["DEEPEVAL_PER_ATTEMPT_TIMEOUT_SECONDS_OVERRIDE"] = "900"

GOLDENSET_PATH = PROJECT_ROOT / "goldens" / "Correctness.json"
THRESHOLD = 0.6
MAX_CASES = 10

# Score ranges used by every rubric (worst -> best)
SCORE_RANGES = [(0, 2), (3, 4), (5, 6), (7, 8), (9, 10)]


def make_rubric(descriptions):
    """descriptions = 5 sentences, from worst to best."""
    rubric = []
    for score_range, text in zip(SCORE_RANGES, descriptions):
        rubric.append(Rubric(score_range=score_range, expected_outcome=text))
    return rubric


def build_metrics(judge):
    with_reference = [
        SingleTurnParams.INPUT,
        SingleTurnParams.ACTUAL_OUTPUT,
        SingleTurnParams.EXPECTED_OUTPUT,
    ]
    without_reference = [
        SingleTurnParams.INPUT,
        SingleTurnParams.ACTUAL_OUTPUT,
    ]

    correctness = GEval(
        name="Correctness",
        evaluation_steps=[
            "Identify the main question or requirement in the input.",
            "Identify the key facts, claims, or conclusions in the expected output.",
            "Check whether the actual output gives the same key facts, claims, or conclusions.",
            "Check whether the actual output contradicts the expected output.",
            "Ignore differences in wording, formatting, or style when the meaning is the same.",
            "Decide the overall correctness of the actual output.",
        ],
        evaluation_params=with_reference,
        rubric=make_rubric([
            "Completely incorrect. Does not address the question or has major factual errors.",
            "Mostly incorrect. Some relevant information but major errors or missing information.",
            "Partially correct. Has the main idea but some missing or inaccurate information.",
            "Mostly correct. Accurate with only minor omissions or inaccuracies.",
            "Completely correct. Accurately answers the question with all important information.",
        ]),
        threshold=THRESHOLD,
        strict_mode=False,
        model=judge,
    )

    completeness = GEval(
        name="Completeness",
        evaluation_steps=[
            "Identify the main question or requirements in the input.",
            "Identify all important facts and points in the expected output.",
            "Check which important points are covered by the actual output.",
            "Identify important information that is missing from the actual output.",
            "Decide if the missing information is minor or serious.",
            "Ignore differences in wording, formatting, or style.",
        ],
        evaluation_params=with_reference,
        rubric=make_rubric([
            "Very incomplete. Misses most of the important information.",
            "Mostly incomplete. Some important information but misses several major points.",
            "Partially complete. Covers the main points but misses some important information.",
            "Mostly complete. Covers nearly everything with only minor omissions.",
            "Fully complete. Covers all important information.",
        ]),
        threshold=THRESHOLD,
        strict_mode=False,
        model=judge,
    )

    style = GEval(
        name="Style",
        evaluation_steps=[
            "Check whether the response is clear and easy to understand.",
            "Check whether the ideas are organized in a logical way.",
            "Check whether the tone is appropriate and consistent.",
            "Check for unnecessary repetition, long-windedness, or awkward phrasing.",
            "Do NOT judge facts or completeness. Judge writing style only.",
        ],
        evaluation_params=without_reference,
        rubric=make_rubric([
            "Very poor style. Hard to read, confusing, or very repetitive.",
            "Poor style. Noticeable problems with clarity, organization, or tone.",
            "Acceptable style. Understandable but with some issues.",
            "Good style. Clear and well organized with only minor issues.",
            "Excellent style. Very clear, concise, organized, and professional.",
        ]),
        threshold=THRESHOLD,
        strict_mode=False,
        model=judge,
    )

    grammar = GEval(
        name="Grammar",
        evaluation_steps=[
            "Check sentence structure and whether sentences are complete.",
            "Check subject-verb agreement, verb tense, articles, and prepositions.",
            "Check spelling and punctuation.",
            "Do NOT judge facts, completeness, or relevance. Judge grammar only.",
        ],
        evaluation_params=without_reference,
        rubric=make_rubric([
            "Very poor grammar. Many serious errors that hurt readability.",
            "Poor grammar. Frequent errors that are noticeable.",
            "Acceptable grammar. Some errors but still understandable.",
            "Good grammar. Correct overall with only minor errors.",
            "Excellent grammar. Virtually no errors.",
        ]),
        threshold=THRESHOLD,
        strict_mode=False,
        model=judge,
    )

    return [correctness, completeness, grammar, style]


def run(rag=None, max_cases=MAX_CASES):
    """Run the application-quality eval and return a summary for each metric."""
    rag = rag or RAGPipeline()
    judge = LocalOllamaDeepEvalModel()
    goldens = load_goldens(GOLDENSET_PATH)

    test_cases = []

    for g in goldens[:max_cases]:
        result = rag.invoke(g["query"])

        # ideal_context is a LIST of text chunks -> join into one string
        expected_output = "\n".join(g["ideal_context"])

        test_cases.append(
            LLMTestCase(
                input=g["query"],
                actual_output=result["answer"],
                expected_output=expected_output,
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
    print_summary("APPLICATION QUALITY EVAL", summary)
