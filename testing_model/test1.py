import os

# Turn OFF LangSmith tracing. Your .env has a LangSmith key, so every LLM call tries
# to upload to api.smith.langchain.com. With no internet that hangs ~10s per call.
os.environ["LANGSMITH_TRACING"] = "false"
os.environ["LANGCHAIN_TRACING_V2"] = "false"

from dotenv import load_dotenv
from langchain_openai import ChatOpenAI
from langchain_mistralai import ChatMistralAI
from langchain_ollama import ChatOllama

from deepeval.models.base_model import DeepEvalBaseLLM


class MistralDeepEvalModel(DeepEvalBaseLLM):

    def __init__(self, model_name, api_key):

        self.model_name = model_name

        self.model = ChatMistralAI(
            model=model_name,
            api_key=api_key,
            temperature=0,
            max_retries=5,
            timeout=500,
        )

    def load_model(self):
        return self.model

    def generate(self, prompt: str) -> str:

        response = self.model.invoke(prompt)

        return response.content

    async def a_generate(self, prompt: str):
            async for chunk in self.model.astream(prompt):
                yield chunk.content

    def get_model_name(self) -> str:

        return self.model_name


class OpenRouterDeepEvalModel(DeepEvalBaseLLM):

    def __init__(self, model_name, api_key):

        self.model_name = model_name

        self.model = ChatOpenAI(
            model=model_name,
            api_key=api_key,
            base_url="https://openrouter.ai/api/v1",
            temperature=0,
            max_retries=5,
            timeout=500,
        )

    def load_model(self):
        return self.model

    def generate(self, prompt: str) -> str:

        response = self.model.invoke(prompt)

        return response.content

    async def a_generate(self, prompt: str) -> str:

        response = await self.model.ainvoke(prompt)

        return response.content

    def get_model_name(self) -> str:

        return self.model_name



# class LocalOllamaDeepEvalModel(DeepEvalBaseLLM):

#     def __init__(self):

#         self.model_name = "qwen3:8b"

#         self.model = ChatOpenAI(
#             model="qwen3:8b",
#             api_key="ollama",
#             base_url="http://127.0.0.1:11434/v1",

#             # Deterministic judge
#             temperature=0,

#             # Don't retry unnecessarily
#             max_retries=1,

#             # Request timeout
#             timeout=300,

#             model_kwargs={
#                 # Force valid JSON
#                 "response_format": {"type": "json_object"},

#                 # Disable Qwen thinking
#                 "think": False,

#                 # Limit generated output
#                 "num_predict": 512,
#             }
#         )

#     def load_model(self):
#         return self.model

#     # def generate(self, prompt: str) -> str:

#     #     response = self.model.invoke(prompt)

#     #     return response.content


    
#     def generate(self, prompt: str) -> str:

#         response = self.model.invoke(prompt)

#         print("\n" + "=" * 80)
#         print("RAW DEEPEVAL OUTPUT")
#         print("=" * 80)

#         print(repr(response.content))

#         print("=" * 80)

#         return response.content

#     async def stream_result(self, prompt: str):
#             async for chunk in self.model.astream(prompt):
#                 yield chunk.content


#     async def a_generate(self, prompt: str) -> str:
#         response = await self.model.ainvoke(prompt)
#         return response.content

    

#     def get_model_name(self) -> str:

#         return self.model_name




class LocalOllamaDeepEvalModel(DeepEvalBaseLLM):

    def __init__(self):

        self.model_name = "qwen3:8b"

        self.model = ChatOllama(
            model="qwen3:8b",

            temperature=0,

            # The judge writes a JSON verdict for EVERY retrieved chunk.
            # 250 tokens cut the JSON in half -> "invalid JSON" error.
            # num_predict=2048,

            # num_ctx=8192,

            keep_alive="10m",

            format="json",

            reasoning=False,
        )

    def load_model(self):
        return self.model

    def generate(self, prompt: str) -> str:

        response = self.model.invoke(prompt)

        return response.content

    async def a_generate(self, prompt: str) -> str:

        response = await self.model.ainvoke(prompt)

        return response.content

    def get_model_name(self) -> str:

        return self.model_name