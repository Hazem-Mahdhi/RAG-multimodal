# Multimodal RAG ColPali

Project for multimodal retrieval with ColPali,
vision-language generation, and `llm_as_a_judge` evaluation.

The repository contains the reusable code and configuration only. The original
documents, images, embeddings, evaluation dataset, model cache, and interface
screenshots are intentionally excluded because they belong to a private
document collection.

![Multimodal RAG interface preview](./rag-visual.png)

## Technical choices

- The source documents contain both textual content and visual information,
  including charts and software screenshots. A multimodal retrieval approach
  is therefore more suitable than a text-only pipeline for this use case.
- ColPali is used to retrieve relevant document images using late-interaction
  embeddings.
- A vision-language model generates answers from the retrieved images.
- Ollama is the default local LLM provider, while an OpenAI-compatible
  provider is included as an alternative interface.
- `llm_as_a_judge` evaluates context relevance, faithfulness, and correctness.
- Retrieval experiments compare different values of `k` and the similarity
  threshold.

## Future improvements

- Add a lightweight Ollama connectivity test before loading ColPali.
- Improve error messages for missing embeddings, unavailable models, and
  unreachable LLM services.
- Make retrieval and image-processing parameters configurable through `.env`.
- Add lightweight tests for provider selection, image message construction,
  crop generation, and judge JSON parsing.
- Improve the resumability of evaluation and hyperparameter-search runs.
- Add an explicit ColPali download command and document offline usage.
- Add a GPU-enabled Docker profile while keeping the CPU profile available.
- Test the OpenAI-compatible provider with a real vision API.

## Structure

- `src/`: core project logic (ColPali, LLM providers, and utilities)
- `app/`: Streamlit interface
- `scripts/` : scripts for PDF conversion, embedding generation, evaluation, and parameter search
- `data/`: local PDFs, images, embeddings, and evaluation data
- `models/`: local models, not versioned
- `results/`: CSV outputs, not versioned

## Local installation

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
cp .env.example .env
```

Place PDFs in `data/pdf/`, then convert them into crops:

```bash
python3 -m scripts.convert_pdfs_to_images
```

Each page produces `0-50%`, `25-75%`, and `50-100%` crops. When a next page
exists, a fourth crop combines `75-100%` of the current page with `0-25%` of
the next page.

Generate the embeddings:

```bash
python3 -m scripts.generate_embeddings
```

Run the interface:

```bash
streamlit run app/interface.py
```

The default provider is Ollama. Install and start Ollama, then download the
selected vision model:

```bash
ollama pull qwen2.5vl
```

The provider is selected in `.env`:

```env
LLM_PROVIDER=ollama
LLM_MODEL=qwen2.5vl
LLM_API_URL=http://host.docker.internal:11434/v1/chat/completions
```

`host.docker.internal` lets the container reach Ollama installed on the host
on Docker Desktop and on Linux with the `host-gateway` entry in
`docker-compose.yml`. Ollama must listen on an address reachable from Docker.
On Linux, configure the Ollama service with `OLLAMA_HOST=0.0.0.0:11434`.

An OpenAI-compatible provider is also included for compatibility with remote
APIs.

```env
LLM_PROVIDER=openai
LLM_MODEL=your-vision-model
LLM_API_URL=https://api.example.com/v1/chat/completions
LLM_API_KEY=your-api-key
```

Both providers expose the same interface through `LLMProvider.generate(messages)`.

The `scripts.evaluate` and `scripts.search_hyperparameters` commands preserve
the experiments and CSV outputs from the original project.

For evaluation, provide a local CSV at
`data/evaluation/evaluation_dataset.csv` with the question and ground-truth
columns used by the scripts. This file is intentionally not included.
If you keep a private dataset elsewhere, set `TEST_DATASET_PATH` in your local
`.env` file.

## Docker

```bash
cp .env.example .env
docker compose up --build
```

The `data/`, `models/`, and `results/` directories are mounted from the host
machine. Large models are therefore not included in the Docker image.

ColPali is a separate retrieval model from the vision LLM. Run
`scripts.convert_pdfs_to_images` first, then
`scripts.generate_embeddings`; the latter downloads ColPali from Hugging Face
automatically if it is not already cached. The model name is configured in
`src/config.py`; no ColPali model is bundled in the Docker image. The first
embedding generation therefore requires Internet access and sufficient disk
space. The Hugging Face cache is mounted in `models/huggingface` so it can be
reused after rebuilding the image.

## Privacy and portfolio scope

The public version demonstrates the engineering work without publishing
client-specific content. The application code is generic; local documents and
evaluation data remain outside version control.
