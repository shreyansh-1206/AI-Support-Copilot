
from rag import retrieve_documents, get_context, retrieve_documents


class FakeDocument:
    def __init__(self, page_content, source):
        self.page_content = page_content
        self.metadata = {"source": source}


class FakeVectorStore:
    def __init__(self, documents):
        self.documents = documents
        self.received_query = None
        self.received_k = None

    def similarity_search(self, query, k):
        self.received_query = query
        self.received_k = k
        return self.documents[:k]


def test_retrieve_documents():
    docs = [
        FakeDocument("Refunds are available within 7 days.", "refund_policy.txt"),
        FakeDocument("Returns are accepted within 10 days.", "return_policy.txt")
    ]

    store = FakeVectorStore(docs)

    result = retrieve_documents(store, "refund policy")

    assert len(result) == 2
    assert store.received_query == "refund policy"
    assert store.received_k == 3


def test_retrieve_documents_top_k():
    docs = [
        FakeDocument("Document 1", "one.txt"),
        FakeDocument("Document 2", "two.txt"),
        FakeDocument("Document 3", "three.txt")
    ]

    store = FakeVectorStore(docs)

    result = retrieve_documents(store, "test query", top_k=2)

    assert len(result) == 2
    assert store.received_k == 2


def test_get_context():
    docs = [
        FakeDocument("Refunds are available within 7 days.", "data/refund_policy.txt"),
        FakeDocument("Returns are accepted within 10 days.", "data/return_policy.txt")
    ]

    store = FakeVectorStore(docs)

    context, sources = get_context(store, "refund policy")

    assert "Refunds are available within 7 days." in context
    assert "Returns are accepted within 10 days." in context
    assert sources == ["refund_policy.txt", "return_policy.txt"]


def test_get_context_empty_results():
    store = FakeVectorStore([])

    context, sources = get_context(store, "unknown query")

    assert context == ""
    assert sources == []


def test_get_context_missing_source():
    doc = FakeDocument("Some policy information.", None)
    doc.metadata = {}

    store = FakeVectorStore([doc])

    context, sources = get_context(store, "policy")

    assert "Some policy information." in context
    assert sources == ["Unknown"]
