# RAG Pipeline Orchestrator

This project implements and evaluates a **Retrieval-Augmented Generation (RAG)** pipeline using a single Project Gutenberg book and the NarrativeQA dataset.  
The goal is to keep things minimal while still offering a complete, end-to-end executable pipeline.

---

## Features

- **Book ingestion & cleaning** – Downloads a Project Gutenberg book and preprocesses it.  
- **Chunking** – Splits text into hierarchical parent and child chunks.  
- **Embeddings + Vector DB** – Encodes child chunks into embeddings and indexes them with **Qdrant**.  
- **Retrieval + Reranking** – Retrieves top-k passages via semantic search, with optional reranking.  
- **Generation** – Uses a causal LLM (e.g., Gemma-3-1B-IT) for answer generation.  
- **Evaluation** – Benchmarks baseline vs. RAG answers on NarrativeQA using **BLEU-4** and **ROUGE-L**.  
- **Orchestration** – Modular pipeline stages for download, indexing, baseline evaluation, RAG evaluation, and combined metrics.

---

## Project Structure

```
.
├── data/            # Downloaded / cleaned data, embeddings, Qdrant index
├── results/         # Predictions, detailed RAG outputs, metrics
├── rag_pipeline.py  # Main orchestrator (this script)
└── README.md        # Project documentation
```

---

##  Requirements

Install dependencies:

```bash
pip install -r requirements.txt
```

**Key dependencies:**
- torch  
- transformers  
- datasets  
- evaluate  
- qdrant-client  
- sentence-transformers  
- tqdm  
- python-dotenv  
- huggingface_hub  

---

## Authentication

Create a `.env` file in the project root and add your Hugging Face token:

```env
HUGGINGFACE_TOKEN=your_hf_token_here
```

The script automatically loads it and logs in.

---

## Usage

The script supports multiple phases via CLI:

```bash
python rag_pipeline.py --phase <phase>
```

### Available phases
- **download** → Download and preprocess the book.  
- **index** → Build embeddings and Qdrant index.  
- **baseline** → Run LLM directly on NarrativeQA questions (no retrieval).  
- **rag** → Run retrieval-augmented generation with Qdrant.  
- **all (default)** → Run everything end-to-end.  

---

### Example commands

Run entire pipeline (default):

```bash
python rag_pipeline.py
```

Only download and clean the book:

```bash
python rag_pipeline.py --phase download
```

Build embeddings and index:

```bash
python rag_pipeline.py --phase index
```

Run baseline evaluation:

```bash
python rag_pipeline.py --phase baseline
```

Run RAG evaluation:

```bash
python rag_pipeline.py --phase rag
```

Run all stages + store metrics:

```bash
python rag_pipeline.py --phase all
```

---

## Outputs

Results are stored in the `results/` folder:

- **baseline_predictions.json** – Predictions without retrieval  
- **rag_predictions.json** – Predictions with retrieval  
- **rag_detailed_results.json** – Predictions + retrieved passages & scores  
- **metrics.json** – Final comparison of baseline vs. RAG (BLEU-4, ROUGE-L)  

---

## Metrics

- **BLEU-4** – Measures n-gram overlap with reference answers.  
- **ROUGE-L** – Measures longest common subsequence overlap.  

These are computed automatically and saved in `metrics.json`.

---

## Notes

- Designed for resource-constrained environments (e.g., Google Colab free tier).  
- Uses **Gemma-3-1B-IT** as the default LLM (changeable in settings).  
- Reranking is optional; controlled via `SETTINGS.rerank_model`.  
