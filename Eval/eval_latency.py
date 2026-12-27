import sys
import asyncio
import math
import time
from pathlib import Path


# ============================================================
# PROJECT PATH
# ============================================================

PROJECT_ROOT = Path(__file__).resolve().parent.parent

if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))


# ============================================================
# IMPORTS
# ============================================================

from Src.rag_pipline import RAGPipeline
from Src.generator import rag_generator_async, rag_generator_sync


# ============================================================
# CONFIGURATION
# ============================================================

REPEAT_COUNT = 5
WARMUP_COUNT = 2

MEASURE_TTFT = True

# P95 latency thresholds
TOTAL_P95_THRESHOLD_MS = 5000
TTFT_P95_THRESHOLD_MS = 10000


# ============================================================
# TEST QUESTIONS
# ============================================================

QUESTIONS = [
    "What is the difference between reference-based and reference-free evals?",
    "Explain what faithfulness measures in a RAG pipeline.",
    "How does the G-Eval metric assign a score?",
    "What is MMLU and why is contamination a problem?",
]


# ============================================================
# BASIC END-TO-END RAG
# ============================================================

def run_rag_pipeline(pipeline, query):
    """
    Run the normal RAG pipeline.

    Flow:

    query
       ↓
    retrieval + reranking
       ↓
    generation
       ↓
    answer
    """

    result = pipeline.invoke(query)

    return result["answer"]


# ============================================================
# STAGE-LEVEL NON-STREAMING MEASUREMENT
# ============================================================

def run_stage_component_rag(pipeline, query):
    """
    Measure:

    1. Retrieval + reranking
    2. Generation
    3. Total RAG latency

    Returns latency in milliseconds.
    """

    # --------------------------------------------------------
    # Start timer
    # --------------------------------------------------------

    t0 = time.perf_counter()

    # --------------------------------------------------------
    # Retrieval + reranking
    # --------------------------------------------------------

    docs = pipeline.reranking.invoke(query)

    t1 = time.perf_counter()

    # --------------------------------------------------------
    # Build context
    # --------------------------------------------------------

    content = []

    for doc in docs:
        content.append(doc)

    # --------------------------------------------------------
    # Generation
    # --------------------------------------------------------

    # We call the generator directly (not pipeline.invoke) because
    # pipeline.invoke would run retrieval + reranking a second time
    # and that time would be counted as generation.
    answer = rag_generator_sync(query, content)

    t2 = time.perf_counter()

    # --------------------------------------------------------
    # Latencies
    # --------------------------------------------------------

    rerank_ms = (t1 - t0) * 1000

    total_ms = (t2 - t0) * 1000

    generation_ms = total_ms - rerank_ms

    return {
        "answer": answer,
        "rerank_ms": rerank_ms,
        "generation_ms": generation_ms,
        "total_ms": total_ms,
    }


# ============================================================
# STREAMING MEASUREMENT
# ============================================================

async def run_stage_component_stream(pipeline, query):
    """
    Measure streaming generation.

    Measures:

    1. Retrieval + reranking
    2. TTFT
    3. Generation time
    4. Total time
    """

    # --------------------------------------------------------
    # Start timer
    # --------------------------------------------------------

    t0 = time.perf_counter()

    # --------------------------------------------------------
    # Retrieval + reranking
    # --------------------------------------------------------

    docs = pipeline.reranking.invoke(query)

    t1 = time.perf_counter()

    # --------------------------------------------------------
    # Build context
    # --------------------------------------------------------

    content = []

    for doc in docs:
        content.append(doc)

    # --------------------------------------------------------
    # Streaming generation
    # --------------------------------------------------------

    first_token_time = None

    pieces = []

    async for piece in rag_generator_async(
        query,
        context=content
    ):

        # ----------------------------------------------------
        # First generated token/chunk
        # ----------------------------------------------------

        if first_token_time is None:
            first_token_time = time.perf_counter()

        pieces.append(piece)

    # --------------------------------------------------------
    # Generation finished
    # --------------------------------------------------------

    t2 = time.perf_counter()

    # --------------------------------------------------------
    # Latencies
    # --------------------------------------------------------

    rerank_ms = (t1 - t0) * 1000

    total_ms = (t2 - t0) * 1000

    generation_ms = (t2 - t1) * 1000

    # --------------------------------------------------------
    # TTFT
    # --------------------------------------------------------

    if first_token_time is not None:

        ttft_ms = (
            first_token_time - t0
        ) * 1000

    else:

        ttft_ms = float("nan")

    # --------------------------------------------------------
    # Final answer
    # --------------------------------------------------------

    answer = "".join(pieces)

    return {
        "answer": answer,
        "rerank_ms": rerank_ms,
        "generation_ms": generation_ms,
        "total_ms": total_ms,
        "ttft_ms": ttft_ms,
    }


# ============================================================
# PERCENTILE
# ============================================================

def latency_distribution(values, percentile):
    """
    Calculate percentile using linear interpolation.

    Example:

    values = [100, 200, 300, 400, 500]

    P50 = 300
    P95 = interpolated value
    """

    # Remove NaN values
    valid_values = []

    for value in values:

        if not math.isnan(value):
            valid_values.append(value)

    if not valid_values:
        return float("nan")

    # Sort values
    sorted_values = sorted(valid_values)

    # Percentile position
    k = (
        len(sorted_values) - 1
    ) * (percentile / 100)

    low = math.floor(k)
    high = math.ceil(k)

    # Exact index
    if low == high:
        return sorted_values[int(k)]

    # Interpolation
    result = (
        sorted_values[low] * (high - k)
        +
        sorted_values[high] * (k - low)
    )

    return result


# ============================================================
# AVERAGE
# ============================================================

def average(values):
    """
    Calculate average while ignoring NaN.
    """

    valid_values = []

    for value in values:

        if not math.isnan(value):
            valid_values.append(value)

    if not valid_values:
        return float("nan")

    return sum(valid_values) / len(valid_values)


# ============================================================
# SUMMARY
# ============================================================

def summarize(values):
    """
    Return:

    average
    p50
    p95
    p99
    min
    max
    """

    valid_values = []

    for value in values:

        if not math.isnan(value):
            valid_values.append(value)

    if not valid_values:

        return {
            "avg": float("nan"),
            "p50": float("nan"),
            "p95": float("nan"),
            "p99": float("nan"),
            "min": float("nan"),
            "max": float("nan"),
        }

    return {
        "avg": average(valid_values),
        "p50": latency_distribution(valid_values, 50),
        "p95": latency_distribution(valid_values, 95),
        "p99": latency_distribution(valid_values, 99),
        "min": min(valid_values),
        "max": max(valid_values),
    }


# ============================================================
# PRINT SUMMARY
# ============================================================

def print_summary(name, values):
    """
    Print latency statistics.
    """

    result = summarize(values)

    print()
    print("=" * 70)
    print(name)
    print("=" * 70)

    print(f"Average : {result['avg']:.2f} ms")
    print(f"P50     : {result['p50']:.2f} ms")
    print(f"P95     : {result['p95']:.2f} ms")
    print(f"P99     : {result['p99']:.2f} ms")
    print(f"Min     : {result['min']:.2f} ms")
    print(f"Max     : {result['max']:.2f} ms")


# ============================================================
# BENCHMARK
# ============================================================

async def benchmark(pipeline):
    """
    Complete latency benchmark.

    Warmup
       ↓
    Measurement
       ↓
    Statistics
       ↓
    SLO check
    """

    # ========================================================
    # WARMUP
    # ========================================================

    print()
    print("=" * 70)
    print("WARMUP")
    print("=" * 70)

    print(
        f"Running {WARMUP_COUNT} warmup passes "
        f"over {len(QUESTIONS)} questions..."
    )

    for warmup in range(WARMUP_COUNT):

        print(
            f"Warmup pass {warmup + 1}/{WARMUP_COUNT}"
        )

        for question in QUESTIONS:

            run_rag_pipeline(
                pipeline,
                question
            )

    print()
    print("Warmup complete.")
    print("Starting latency measurement...")


    # ========================================================
    # STORAGE
    # ========================================================

    total_latencies = []

    rerank_latencies = []

    generation_latencies = []

    ttft_latencies = []

    answer_lengths = []


    # ========================================================
    # MEASUREMENT
    # ========================================================

    for question_index, question in enumerate(
        QUESTIONS,
        start=1
    ):

        print()
        print("-" * 70)

        print(
            f"Question {question_index}/{len(QUESTIONS)}"
        )

        print(question)

        print("-" * 70)


        for run in range(1, REPEAT_COUNT + 1):

            print(
                f"Run {run}/{REPEAT_COUNT}...",
                end=" ",
                flush=True
            )


            # ------------------------------------------------
            # Non-streaming measurement
            # ------------------------------------------------

            result = run_stage_component_rag(
                pipeline,
                question
            )


            total_latencies.append(
                result["total_ms"]
            )

            rerank_latencies.append(
                result["rerank_ms"]
            )

            generation_latencies.append(
                result["generation_ms"]
            )


            answer_lengths.append(
                len(result["answer"])
            )


            # ------------------------------------------------
            # Streaming / TTFT measurement
            # ------------------------------------------------

            if MEASURE_TTFT:

                stream_result = (
                    await run_stage_component_stream(
                        pipeline,
                        question
                    )
                )

                ttft_latencies.append(
                    stream_result["ttft_ms"]
                )


            print(
                f"Total={result['total_ms']:.2f} ms"
            )


    # ========================================================
    # RESULTS
    # ========================================================

    print()
    print()
    print("#" * 70)
    print("LATENCY RESULTS")
    print("#" * 70)


    # --------------------------------------------------------
    # Total
    # --------------------------------------------------------

    print_summary(
        "END-TO-END LATENCY",
        total_latencies
    )


    # --------------------------------------------------------
    # Retrieval + reranking
    # --------------------------------------------------------

    print_summary(
        "RETRIEVAL + RERANKING LATENCY",
        rerank_latencies
    )


    # --------------------------------------------------------
    # Generation
    # --------------------------------------------------------

    print_summary(
        "GENERATION LATENCY",
        generation_latencies
    )


    # --------------------------------------------------------
    # TTFT
    # --------------------------------------------------------

    if MEASURE_TTFT:

        print_summary(
            "TIME TO FIRST TOKEN (TTFT)",
            ttft_latencies
        )


    # ========================================================
    # ANSWER LENGTH
    # ========================================================

    print()
    print("=" * 70)
    print("ANSWER LENGTH")
    print("=" * 70)

    print(
        f"Average characters : "
        f"{average(answer_lengths):.2f}"
    )

    print(
        f"Minimum characters : "
        f"{min(answer_lengths)}"
    )

    print(
        f"Maximum characters : "
        f"{max(answer_lengths)}"
    )


    # ========================================================
    # SLO CHECK
    # ========================================================

    total_summary = summarize(
        total_latencies
    )

    total_p95 = total_summary["p95"]


    print()
    print("=" * 70)
    print("SLO CHECK")
    print("=" * 70)

    print(
        f"Total P95 latency : "
        f"{total_p95:.2f} ms"
    )

    print(
        f"Allowed P95      : "
        f"{TOTAL_P95_THRESHOLD_MS:.2f} ms"
    )


    if total_p95 <= TOTAL_P95_THRESHOLD_MS:

        print("STATUS            : PASS")

    else:

        print("STATUS            : FAIL")


    # ========================================================
    # TTFT SLO
    # ========================================================

    if MEASURE_TTFT:

        ttft_summary = summarize(
            ttft_latencies
        )

        ttft_p95 = ttft_summary["p95"]


        print()

        print(
            f"TTFT P95         : "
            f"{ttft_p95:.2f} ms"
        )

        print(
            f"Allowed TTFT P95 : "
            f"{TTFT_P95_THRESHOLD_MS:.2f} ms"
        )


        if ttft_p95 <= TTFT_P95_THRESHOLD_MS:

            print("TTFT STATUS       : PASS")

        else:

            print("TTFT STATUS       : FAIL")


    # ========================================================
    # FINAL INFORMATION
    # ========================================================

    total_runs = (
        len(QUESTIONS)
        * REPEAT_COUNT
    )

    print()
    print("=" * 70)
    print("BENCHMARK COMPLETE")
    print("=" * 70)

    print(
        f"Questions : {len(QUESTIONS)}"
    )

    print(
        f"Repeats   : {REPEAT_COUNT}"
    )

    print(
        f"Measured  : {total_runs} runs"
    )


# ============================================================
# MAIN
# ============================================================

async def main():

    print()
    print("=" * 70)
    print("RAG OPERATIONAL LATENCY EVALUATION")
    print("=" * 70)

    print()
    print("Initializing RAG pipeline...")

    pipeline = RAGPipeline(
        retriever_fetch=10,
        retriever_top_k=5
    )

    print("RAG pipeline initialized.")

    await benchmark(
        pipeline
    )


# ============================================================
# ENTRY POINT
# ============================================================

if __name__ == "__main__":

    asyncio.run(main())