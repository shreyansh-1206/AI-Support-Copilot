
import os
from dotenv import load_dotenv
from google import genai
from ragas.llms import llm_factory
from ragas.metrics.collections import Faithfulness

load_dotenv()

client = genai.Client(api_key=os.getenv("GEMINI_API"))
llm = llm_factory(
    os.getenv("GEMINI_MODEL"),
    provider="google",
    client=client
)

metric = Faithfulness(llm=llm)

result = metric.score(
    user_input="How long does standard shipping take?",
    response="Standard shipping takes 3 to 7 business days after dispatch.",
    retrieved_contexts=[
        "Standard shipping typically takes 3–7 business days after dispatch."
    ]
)

print("Faithfulness score:", result.value)
print("Reason:", result.reason)
