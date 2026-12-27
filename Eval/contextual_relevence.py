from deepeval.metrics.contextual_relevancy import ContextualRelevancyTemplate
# from deepeval.metrics import ContextualRelevancyMetric


class CustomTemplate(ContextualRelevancyTemplate):

    @staticmethod
    def generate_verdicts(input: str, context: str):

        return f"""
You are an evaluation model.

Determine whether each piece of the provided context is relevant
to answering the user's input.

You MUST return ONLY valid JSON.
Do NOT write explanations.
Do NOT use markdown.
Do NOT use ```json.
Do NOT add text before or after the JSON.

Use exactly this format:

{{
  "verdicts": [
    {{
      "verdict": "yes",
      "statement": "short statement"
    }}
  ]
}}

The verdict MUST be either:
- "yes"
- "no"

Input:
{input}

Context:
{context}

Return ONLY the JSON object.
"""