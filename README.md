# AI Support Copilot

An LLM-powered customer support assistant for a fictional e-commerce company. It uses Retrieval-Augmented Generation (RAG) to answer customer questions using policy documents, with prompt management and observability through Langfuse.

## Features

- **RAG pipeline:** Retrieves relevant policy documents using FAISS vector search.
- **Document processing:** Loads text-based policy documents and splits them into smaller chunks.
- **Semantic embeddings:** Uses Sentence Transformers (`all-MiniLM-L6-v2`).
- **LLM integration:** Generates answers using the Google Gemini API.
- **Prompt management:** Fetches and compiles versioned prompts from Langfuse.
- **Observability:** Tracks retrieval and generation through Langfuse.
- **Evaluation:** Includes a Ragas evaluation setup and Pytest unit tests.
- **Containerization:** Docker support for running the application.
- **CI:** GitHub Actions workflow runs tests and builds the Docker image.

## Architecture

```text
Customer Question
       |
       v
   Streamlit UI
       |
       v
  FAISS Retrieval
       |
       v
 Retrieved Policy Context
       |
       v
 Langfuse Prompt Management
       |
       v
    Gemini API
       |
       v
 Generated Support Answer
```

**Supporting components:**
- Pytest and Ragas: Testing and evaluation
- Langfuse: Prompt management and observability
- Docker: Containerization
- GitHub Actions: Continuous integration

## Tech Stack

| Component | Technology |
|---|---|
| Frontend | Streamlit |
| LLM | Google Gemini |
| RAG Framework | LangChain |
| Vector Store | FAISS |
| Embeddings | Sentence Transformers |
| Prompt Management | Langfuse |
| Observability | Langfuse |
| Evaluation | Ragas |
| Testing | Pytest |
| Containerization | Docker |
| CI/CD | GitHub Actions |

## Project Structure

```text
LLM_OPS/
├── .github/
│   └── workflows/
│       └── ci.yaml
├── data/
│   └── policies/
│       ├── refund_policy.txt
│       ├── return_policy.txt
│       └── shipping_policy.txt
├── evaluation/
│   ├── dataset.json
│   ├── run_ragas_eval.py
│   └──/run_langfuse.py
├── tests/
│   └── test_rag.py
├── app.py
├── rag.py
├── requirements.txt
├── Dockerfile
├── .dockerignore
├── .gitignore
├── .env.example
└── pytest.ini
```

## Getting Started

### 1. Clone the repository

```bash
git clone https://github.com/shreyansh-1206/AI-Support-Copilot.git
cd AI-Support-Copilot
```

### 2. Create a virtual environment

```bash
python -m venv venv
```

Activate it on Windows:

```powershell
.\venv\Scripts\Activate.ps1
```

### 3. Install dependencies

```bash
python -m pip install --upgrade pip
pip install -r requirements.txt
```

### 4. Configure environment variables

Create a `.env` file using `.env.example` as a template.

Required configuration:

```env
GEMINI_API=your_gemini_api_key
GEMINI_MODEL=your_gemini_model_name

LANGFUSE_PUBLIC_KEY=your_langfuse_public_key
LANGFUSE_SECRET_KEY=your_langfuse_secret_key
LANGFUSE_HOST=https://cloud.langfuse.com

EMBEDDING_MODEL=sentence-transformers/all-MiniLM-L6-v2
```

Never commit your actual `.env` file or API credentials.

### 5. Configure Langfuse

Create a prompt named `prompt1` in Langfuse.

The prompt should contain the variables:

- `{{context}}`
- `{{question}}`

Assign the `production` label to the prompt version you want the application to use.

### 6. Run the application

```bash
streamlit run app.py
```

Open the local Streamlit URL shown in your terminal.

## Testing

Run the unit tests:

```bash
python -m pytest -v
```

The current unit test suite contains five passing tests covering document retrieval and context generation.

## Docker

Build the image:

```bash
docker build -t ai-support-copilot .
```

Run the container:

```bash
docker run --env-file .env -p 8501:8501 ai-support-copilot
```

Open:

```text
http://localhost:8501
```

## Continuous Integration

The GitHub Actions workflow:

1. Checks out the repository.
2. Sets up Python 3.11.
3. Installs project dependencies.
4. Runs Pytest.
5. Builds the Docker image.

The workflow runs on pushes and pull requests targeting `main`.

## Current Limitations

- The knowledge base currently contains a small set of text-based e-commerce policies.
- Retrieval uses top-k similarity search without a calibrated relevance threshold.
- The application does not currently connect to live order-management systems.
- Evaluation coverage and retrieval-quality benchmarking can be expanded.
- The application is a portfolio project and has not been validated for production workloads.

## Future Improvements

- Expand the policy knowledge base.
- Improve retrieval relevance and evaluate retrieval quality.
- Compare prompt versions using a consistent evaluation dataset.
- Add response feedback and human escalation.
- Improve error handling and request validation.
- Add deployment and performance monitoring.

## Author

**Shreyansh**

AI Support Copilot — RAG, LLMOps, Prompt Management and Observability.
