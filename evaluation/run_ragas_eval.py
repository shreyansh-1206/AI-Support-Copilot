import time
import json
import os
import sys
from pathlib import Path

from dotenv import load_dotenv
from google import genai
from langfuse import get_client
from ragas.llms import llm_factory
from ragas.metrics.collections import Faithfulness

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT))
os.chdir(PROJECT_ROOT)

load_dotenv(PROJECT_ROOT / ".env")

from rag import create_vector_store, get_relevant_context


def main():
    gemini_api = os.getenv("GEMINI_API")
    gemini_model = os.getenv("GEMINI_MODEL")

    if not gemini_api or not gemini_model:
        raise ValueError("GEMINI_API and GEMINI_MODEL must be configured.")

    if not os.getenv("LANGFUSE_PUBLIC_KEY") or not os.getenv("LANGFUSE_SECRET_KEY"):
        raise ValueError("Langfuse API keys must be configured.")

    dataset_path = PROJECT_ROOT / "evaluation" / "dataset.json"

    with open(dataset_path, "r", encoding="utf-8") as file:
        dataset = json.load(file)

    client = genai.Client(api_key=gemini_api)
    evaluator_llm = llm_factory(
        gemini_model,
        provider="google",
        client=client
    )

    faithfulness = Faithfulness(llm=evaluator_llm)

    langfuse = get_client()

    print("Loading FAISS vector store...")
    vector_store = create_vector_store()

    print("Fetching production prompt from Langfuse...")
    managed_prompt = langfuse.get_prompt(
        "prompt1",
        label="production"
    )

    results = []

    try:
        for index, item in enumerate(dataset, start=1):
            question = item["question"]

            print(f"\nEvaluating {index}/{len(dataset)}: {question}")
            time.sleep(25)

            context, sources, distances = get_relevant_context(
                vector_store,
                question,
                top_k=3
            )

            if not context:
                print("No context retrieved. Skipping faithfulness score.")

                results.append({
                    "question": question,
                    "answer": "I'm sorry, I don't have that information.",
                    "sources": sources,
                    "faithfulness": None
                })
                continue

            compiled_prompt = managed_prompt.compile(
                context=context,
                question=question
            )

            response = client.models.generate_content(
                model=gemini_model,
                contents=compiled_prompt
            )

            answer = response.text or ""

            if not answer.strip():
                print("Gemini returned an empty response. Skipping score.")

                results.append({
                    "question": question,
                    "answer": answer,
                    "sources": sources,
                    "faithfulness": None
                })
                continue

            score = faithfulness.score(
                user_input=question,
                response=answer,
                retrieved_contexts=[context]
            )

            results.append({
                "question": question,
                "answer": answer,
                "sources": sources,
                "distances": distances,
                "faithfulness": score.value
            })

            print("Answer:", answer)
            print("Sources:", sources)
            print("Faithfulness:", score.value)

        valid_scores = [
            result["faithfulness"]
            for result in results
            if result["faithfulness"] is not None
        ]

        print("\n" + "=" * 45)
        print("RAGAS EVALUATION SUMMARY")
        print("=" * 45)
        print("Total questions:", len(dataset))
        print("Successfully scored:", len(valid_scores))

        if valid_scores:
            average = sum(valid_scores) / len(valid_scores)
            print(f"Average Faithfulness: {average:.4f}")
        else:
            print("No questions could be scored.")

        output_path = PROJECT_ROOT / "evaluation" / "results.json"

        with open(output_path, "w", encoding="utf-8") as file:
            json.dump(results, file, indent=4, ensure_ascii=False)

        print("Detailed results saved to:", output_path)

    finally:
        langfuse.flush()


if __name__ == "__main__":
    main()
