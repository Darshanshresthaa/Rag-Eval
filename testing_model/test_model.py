import os

from dotenv import load_dotenv
from langchain_openai import ChatOpenAI

load_dotenv()

model = ChatOpenAI(
            model="qwen3:8b",
            api_key='ollama',
            base_url="http://127.0.0.1:11434/v1",
            temperature=0,
            max_retries=2,
            timeout=500,
        )

response = model.invoke(
    "Explain online evaluation in one sentence."
)

print(response.content)