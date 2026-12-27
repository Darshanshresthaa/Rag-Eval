import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent

if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from langsmith import traceable

from Src.rerank import Reranking
from Src.generator import rag_generator_sync,rag_generator_async

from dotenv import load_dotenv

load_dotenv()


class RAGPipeline:

    def __init__(
        self,
        retriever_fetch=10,
        retriever_top_k=5
    ):

        self.reranking = Reranking(
            fetch=retriever_fetch,
            top_k=retriever_top_k
        )

    @traceable(
        run_type="chain",
        name="RAG_Pipeline"
    )
    @traceable(
    run_type="chain",
    name="RAG_Pipeline"
)
    def invoke(self, query):

        rerank_result = self.reranking.invoke(query)

        content = []

        for doc in rerank_result:
            content.append(doc)

        answer = rag_generator_sync(query, content)

        retrieval_context = []

        for doc in rerank_result:
            retrieval_context.append(doc.page_content)

        return {
            "query": query,
            "retrieval_context": retrieval_context,
            "answer": answer
        }


if __name__ == "__main__":

    query = input(
        "Enter your query: "
    )

#     QUERY = [
#     "What is GSM8K?",
#     "What is MMLU?",
#     "Why do we need LLM evaluation?",
#     "What are LLM evaluations and their types?",
#     "What are online evaluations?",
#     "Can we trust a leaderboard directly when choosing the best model?",
#     "What are benchmarks?"
# ]

    rag = RAGPipeline(
        retriever_fetch=10,
        retriever_top_k=5
    )

    
    result = rag.invoke(
            query
        )
    print(
            f"\nQUERY: {result['query']}"
        )
    print(
            f"\nANSWER:\n{result['answer']}"
        )
    print(
            "\n" + "=" * 80
        )

    print(
            "RERANKED RETRIEVAL CONTEXT"
        )
    print(
            "=" * 80
        )

    for i, content in enumerate(
            result["retrieval_context"],
            start=1
        ):

        print(
                f"\n--- Chunk {i} ---"
            )

        print(
                content
            )