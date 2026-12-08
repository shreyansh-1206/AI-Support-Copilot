
import os
import streamlit as st
# from pathlib import Path
from dotenv import load_dotenv
from google import genai
from langfuse import get_client
from rag import create_vector_store, get_relevant_context

load_dotenv()

GEMINI_API = os.getenv("GEMINI_API")
GEMINI_MODEL = os.getenv("GEMINI_MODEL")

st.set_page_config(
    page_title="LLMOps",
    page_icon=":robot_face:",
    layout="centered"
)

if not GEMINI_API or not GEMINI_MODEL:
    st.error("Please set GEMINI_API and GEMINI_MODEL in your .env file.")
    st.stop()

if not os.getenv("LANGFUSE_PUBLIC_KEY") or not os.getenv("LANGFUSE_SECRET_KEY"):
    st.error("Please configure Langfuse API keys in your .env file.")
    st.stop()

st.title("AI Support Copilot")
st.caption("Your AI-Powered customer support assistant")

client = genai.Client(api_key=GEMINI_API)
langfuse = get_client()

# prompt_path = Path("prompts/support_prompt.txt")
# prompt_template = prompt_path.read_text(encoding="utf-8")
# removed while prompt versioning


@st.cache_resource
def load_vector_store():
    return create_vector_store()


vector_store = load_vector_store()

question = st.text_area(
    "Ask a question about your product or service:",
    height=100
)

if st.button("Get Answer"):

    if not question.strip():
        st.warning("Please enter a question.")

    else:
        normalized_question = question.strip().lower()

        greetings = ["hi", "hello", "hey", "hii", "good morning", "good evening"]

        if normalized_question in greetings:
            st.success("Hello! How can I help you with your order, shipping, returns, or refunds?")

        else:
            with st.spinner("Generating answer..."):

                try:
                    with langfuse.start_as_current_observation(
                        as_type="span",
                        name="ai-support-copilot",
                        input={"question": question}
                    ) as trace:

                        with langfuse.start_as_current_observation(
                            as_type="retriever",
                            name="faiss-retrieval",
                            input={"question": question, "top_k": 3}
                        ) as retrieval:

                            context, sources, distances = get_relevant_context(
                                vector_store,
                                question
                            )

                            retrieval.update(
                                output={
                                    "sources": sources,
                                    "distances": distances,
                                    "retrieved_context": context
                                }
                            )

                        if not context:
                            answer = "I'm sorry, I don't have that information."

                        else:
                            # OLD LOCAL PROMPT IMPLEMENTATION:
                            # prompt = prompt_template.format(
                            #     context=context,
                            #     question=question
                            # )

                            # NEW: FETCH PROMPT FROM LANGFUSE
                            managed_prompt = langfuse.get_prompt(
                                "prompt1",
                                label="production"
                            )

                            # NEW: COMPILE PROMPT VARIABLES
                            compiled_prompt = managed_prompt.compile(
                                context=context,
                                question=question
                            )

                            # OLD GENERATION IMPLEMENTATION:
                            # with langfuse.start_as_current_observation(
                            #     as_type="generation",
                            #     name="gemini-answer-generation",
                            #     model=GEMINI_MODEL,
                            #     input=prompt
                            # ) as generation:

                            # NEW GENERATION WITH PROMPT VERSION LINKED
                            with langfuse.start_as_current_observation(
                                as_type="generation",
                                name="gemini-answer-generation",
                                model=GEMINI_MODEL,
                                input=compiled_prompt,
                                prompt=managed_prompt
                            ) as generation:

                                response = client.models.generate_content(
                                    model=GEMINI_MODEL,

                                    # OLD:
                                    # contents=prompt

                                    # NEW:
                                    contents=compiled_prompt
                                )

                                answer = response.text or "I'm sorry, I don't have that information."

                                generation.update(output=answer)

                        trace.update(
                            output={
                                "answer": answer,
                                "sources": sources
                            }
                        )

                    st.success("Answer generated successfully!")
                    st.text_area("Answer:", value=answer, height=350)

                    if sources:
                        st.write("Sources:")
                        for source in sources:
                            st.write(f"- {source}")

                except Exception as e:
                    st.error(f"An error occurred: {e}")
                    st.exception(e)

                finally:
                    langfuse.flush()
