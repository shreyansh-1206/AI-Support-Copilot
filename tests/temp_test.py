from rag import create_vector_store, retrieve_with_scores

vector_store = create_vector_store()

retrieve_with_scores(vector_store, "hi")
retrieve_with_scores(
    vector_store,
    "How long does standard shipping take?"
)