# Advanced RAG Task – Hierarchical Retrieval from Literature on Constrained Resources

## 1. Introduction
This project implements and evaluates a **Retrieval-Augmented Generation (RAG)** system designed to operate under resource-constrained environments (Google Colab free tier).  
The system ingests a single book from **Project Gutenberg**, applies **hierarchical chunking**, indexes embeddings into a local **Qdrant vector database**, and answers questions from the **NarrativeQA** dataset using the **google/gemma-3-1b-it** language model.  

The chosen book for this study is:

- **Title**: *He Walked Around the Horses*  
- **Project Gutenberg ID**: 18807  
- **URL**: [https://www.gutenberg.org/cache/epub/18807/pg18807.txt](https://www.gutenberg.org/cache/epub/18807/pg18807.txt)  

---

## 2. Methodology

### 2.1 Preprocessing
- **Download & Cleaning**: The book text was downloaded, stripped of Gutenberg headers/footers, and normalized (e.g., collapsing whitespace, removing redundant newlines).  
- **QA Alignment**: The NarrativeQA test split was filtered to retain only examples linked to this specific book (Gutenberg ID 18807).

### 2.2 Hierarchical Chunking
- **Parent chunk size**: 2048 characters  
- **Child chunk size**: 512 characters  
- **Stride**: 256 characters  
- **Rationale**: Child chunks provide fine-grained retrieval precision, while parent chunks preserve broader narrative context.

### 2.3 Embeddings & Indexing
- **Embedding model**: `sentence-transformers/all-MiniLM-L6-v2` (22M parameters - lightweight and efficient for Colab free tier).  
- **Vector DB**: **Qdrant (local, on-disk)** simulating persistence and disk I/O constraints.  
- **Indexing strategy**:
  - Child embeddings stored with parent-child mapping.  
  - Ensures retrieved children can be linked back to parent passages.  
  - Supports incremental refreshing of collections to handle memory limits.

### 2.4 Retrieval Strategy
- **Query Encoding**: Questions are embedded with the same model as the child chunks.  
- **Top-k retrieval**: k = 4 (expanded up to 12 candidates when reranking).  
- **Reranker**: `cross-encoder/ms-marco-MiniLM-L-6-v2` (optional).  
- **Context Construction**: Top parent passages are concatenated into a context string capped at 2,500 characters.

### 2.5 Generation
- **LLM**: [`google/gemma-3-1b-it`](https://huggingface.co/google/gemma-3-1b-it).  
### Prompt Template

```text
You are an expert on <Book Title>.
Answer using only the context passages provided.
Infer when possible, otherwise reply exactly once with:
"I don't know based on the provided context."
```
  - **Inference Parameters**:
- max_new_tokens = 80  
- deterministic decoding (no sampling)

---

## 3. Evaluation

### Metrics
- **BLEU-4**: N-gram overlap with reference answers.  
- **ROUGE-L**: Longest common subsequence with reference answers.  

### Baseline
- Zero-shot inference with no retrieved context.

### RAG
- Uses hierarchical retrieval + context-aware generation.

| Approach | BLEU-4 | ROUGE-L | Notes |
|----------|--------|---------|-------|
| Baseline (No RAG) | 0.08 | 0.10| Fast inference, low memory. |
| RAG (Hierarchical) | 0.13| 0.16 | Increased inference time, additional disk usage for Qdrant index. (150 MB) |


---

## 4. Implementation Details

### Libraries
- **Transformers** – LLM and tokenizer.  
- **Sentence-Transformers** – Embedding generation.  
- **Qdrant Client** – On-disk vector database.  
- **Hugging Face Datasets** – NarrativeQA dataset.  
- **Evaluate** – BLEU & ROUGE metrics.  

### Code Highlights
- **Reusable caching** for embeddings and preprocessed text.  
- **Incremental Qdrant refreshing** prevents mismatches between embeddings and stored vectors.  
- **Robust fallback**: If reranker fails, embedding similarity is used.  
- **Post-processing**: Duplicated or noisy answers like “I don’t know” are normalized.

---

## 5. Results & Discussion
- **Performance gain**: RAG significantly outperforms baseline on both BLEU-4 and ROUGE-L.  
- **Qualitative examples**: RAG answers are more grounded in the book’s narrative, reducing hallucinations.  
- **Resource impact**:
- Qdrant indexing consumed notable disk space and memory but was manageable on Colab with batching.  
- LLM inference slowed due to longer input contexts.  
- Overall system remained feasible under free-tier constraints.

---

## 7. Future Improvements

- **Adopt larger or domain-specific LLMs:** Use models beyond `gemma-3-1b-it` for stronger reasoning and richer context synthesis.  
- **Semantic chunking:** Replace fixed-length splits with meaning-aware segmentation for more coherent passages.  
- **Advanced re-ranking:** Integrate state-of-the-art rerankers (e.g., monoT5, ColBERT) to improve passage selection accuracy.  
- **Multi-hop retrieval:** Enable reasoning across multiple passages or chapters to handle complex questions.  

## 8. Conclusion
This study demonstrates the viability of a **hierarchical RAG pipeline** on constrained hardware. Key takeaways:

- **Hierarchical chunking** balances retrieval precision and context breadth.  
- **Lightweight embeddings** (MiniLM) allow scaling to full-book indexing within Colab limits.  
- **Qdrant on-disk** indexing simulates realistic deployment constraints effectively.  
- **Future improvements**: explore adaptive chunk sizing, stronger rerankers, or optimized LLM decoding for longer contexts.

---

