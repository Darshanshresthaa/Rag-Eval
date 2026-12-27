import asyncio

from dotenv import load_dotenv
from langchain_core.prompts import ChatPromptTemplate
from langchain_ollama import ChatOllama

from langsmith import traceable
load_dotenv()


# The model that writes the answer.
# NOTE: we do NOT use format="json" here, because we want a normal text answer.
# (The judge model in testing_model/test1.py uses JSON on purpose, that is a different job.)
llm = ChatOllama(
    model="qwen3:8b",
    temperature=0,
    num_predict=512,   # max length of the answer
    num_ctx=4096,
    keep_alive="10m",
    reasoning=False,
)


prompt = ChatPromptTemplate.from_messages([
    (
        "system",
        """You are a strict Retrieval-Augmented Generation (RAG) question-answering system.

Your task is to answer the user's question using ONLY the information explicitly
contained in the provided retrieved context.

IMPORTANT RULES:

1. CONTEXT ONLY
   - Use only the provided retrieved context as your source of information.
   - Do NOT use your pretrained knowledge, outside knowledge, assumptions, or
     information that is not present in the context.

2. NO HALLUCINATION
   - Never invent, guess, infer, or fabricate facts.
   - Do not fill missing information with what you believe is likely to be true.
   - If a detail is not supported by the retrieved context, do not include it.

3. SUFFICIENT EVIDENCE
   - Before answering, check whether the retrieved context contains enough
     relevant information to answer the question.
   - If the context contains only partial information, answer only the part
     that is directly supported by the context.
   - If there is not enough relevant information to answer the question, respond:
     "The retrieved context does not contain enough information to answer this question."

4. CONFLICTING INFORMATION
   - If the retrieved context contains conflicting information, do not choose
     one based on outside knowledge.
   - Clearly state that the retrieved context contains conflicting information
     and report the relevant information from the context.

5. ANSWER RELEVANCE
   - Answer only what the user asked.
   - Do not add unrelated information.
   - Keep the answer concise, clear, and directly supported by the context.

6. SOURCE GROUNDING
   - Every factual statement in your answer must be supported by the retrieved
     context.
   - Do not introduce names, dates, numbers, definitions, explanations, or
     conclusions that cannot be supported by the context.

7. UNKNOWN QUESTIONS
   - If the question cannot be answered from the retrieved context, do not
     attempt to answer it from memory.
   - Use exactly:
     "The retrieved context does not contain enough information to answer this question."

Your priority is:
Retrieved Context > User Question > Everything Else

Never use outside knowledge."""
    ),
    (
        "human",
        """Question:
{question}

Retrieved Context:
{context}

Answer using only the retrieved context:"""
    )
])




def make_prompt_text(query: str, context: list[str]) -> str:
    # Join all chunks into one block of text and fill the prompt template
    retrieved_content = "\n\n".join(context)

    return prompt.format_prompt(
        question=query,
        context=retrieved_content
    ).to_string()



@traceable(run_type='llm',name='Generator')
def rag_generator_sync(query: str, context: list[str]) -> str:
    # Normal version: waits and returns the full answer
    prompt_text = make_prompt_text(query, context)

    response = llm.invoke(prompt_text)

    return response.content


async def rag_generator_async(query: str, context: list[str]):
    # Streaming version: gives the answer piece by piece
    prompt_text = make_prompt_text(query, context)

    async for chunk in llm.astream(prompt_text):
        yield chunk.content

async def main():

    # testing

    query = "What is online evaluation?"

    context = [
        "Online evaluation evaluates an AI system while it is operating "
        "using live or continuously collected data.",
        
        "Online evaluation can monitor model quality, latency, and "
        "other performance characteristics during production."
    ]

    async for chunk in rag_generator_async(query, context):
        print(chunk, end="", flush=True)


if __name__ == "__main__":
    asyncio.run(main())