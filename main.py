from dotenv import load_dotenv

from Src.retriever import build_retriever
from Src.generator import rag_generator_sync

load_dotenv()


def main(query):
    # Step 1: find the most similar chunks
    results = build_retriever(query)

    context = []

    for i, (doc, score) in enumerate(results, start=1):
        context.append(doc.page_content)

        print(f"Document {i}")
        print(f"Score: {score}")
        print(f"Content: {doc.page_content}")
        print("-" * 60)

    # Step 2: give the chunks to the LLM and get the answer
    print("\nGenerating answer...\n")
    answer = rag_generator_sync(query, context)
    print(answer)


if __name__ == "__main__":
    user_query = input("Enter your query: ")
    main(user_query)
