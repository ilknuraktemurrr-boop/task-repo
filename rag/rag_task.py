"""Lean RAG pipeline orchestrator.

This script wires together the steps needed to evaluate a retrieval-augmented
generation setup on NarrativeQA using a single Project Gutenberg book. The goal
is to keep things minimal while still offering an end-to-end executable entry
point.
"""

from __future__ import annotations

import argparse
import json
import logging
import os
import re
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict, Iterable, List, Sequence, Tuple

import numpy as np
from datasets import load_dataset
from evaluate import load as load_metric
from qdrant_client import QdrantClient, models as qdrant_models
from sentence_transformers import CrossEncoder, SentenceTransformer
from tqdm.auto import tqdm
from transformers import AutoModelForCausalLM, AutoTokenizer
from transformers.utils import logging as hf_logging

from dotenv import find_dotenv, load_dotenv
from huggingface_hub import login as hf_login


# ---------------------------------------------------------------------------
# Base configuration
# ---------------------------------------------------------------------------

hfh_logger = hf_logging.get_logger()
hfh_logger.setLevel("ERROR")

logging.basicConfig(level=logging.INFO, format="[%(asctime)s] %(levelname)s - %(message)s")


@dataclass(frozen=True)
class AppPaths:
    root: Path = Path.cwd()
    data: Path = root / "data"
    results: Path = root / "results"
    qdrant: Path = data / "qdrant"
    clean_book: Path = data / "preprocessed.txt"
    child_embeddings: Path = data / "child_embs.npy"
    baseline_preds: Path = results / "baseline_predictions.json"
    rag_preds: Path = results / "rag_predictions.json"
    rag_details: Path = results / "rag_detailed_results.json"
    metrics: Path = results / "metrics.json"


@dataclass(frozen=True)
class Settings:
    title: str = "He Walked Around the Horses"
    gutenberg_id: int = 18807
    parent_chars: int = 2048
    child_chars: int = 512
    child_stride: int = 256
    top_k: int = 4
    max_context_chars: int = 2500
    embed_model: str = "sentence-transformers/all-MiniLM-L6-v2"
    llm_model: str = "google/gemma-3-1b-it"
    collection: str = "book_chunks"
    rerank_model: str | None = "cross-encoder/ms-marco-MiniLM-L-6-v2"
    rerank_max_candidates: int = 12

    @property
    def book_url(self) -> str:
        gid = self.gutenberg_id
        return f" https://www.gutenberg.org/cache/epub/{gid}/pg{gid}.txt"


PATHS = AppPaths()
SETTINGS = Settings()
DEVICE = "cuda" if os.environ.get("CUDA_VISIBLE_DEVICES") else "cpu"


# ---------------------------------------------------------------------------
# Environment setup
# ---------------------------------------------------------------------------

def prepare_environment() -> None:
    load_dotenv(find_dotenv())
    token = os.getenv("HUGGINGFACE_TOKEN")
    if token:
        hf_login(token=token, add_to_git_credential=False)
    for path in (PATHS.data, PATHS.results, PATHS.qdrant):
        path.mkdir(parents=True, exist_ok=True)


# ---------------------------------------------------------------------------
# Download & Clean Book
# ---------------------------------------------------------------------------

def fetch_and_clean_book(force: bool = False) -> str:
    if PATHS.clean_book.exists() and not force:
        logging.info("Reusing cached book at %s", PATHS.clean_book)
        return PATHS.clean_book.read_text(encoding="utf-8")

    logging.info("Downloading book from %s", SETTINGS.book_url)
    import requests

    response = requests.get(SETTINGS.book_url, timeout=60)
    response.raise_for_status()
    raw = response.text

    # Keep only content between START and END markers
    start = re.search(r"\*\*\* START OF .* \*\*\*", raw, re.I)
    end = re.search(r"\*\*\* END OF .* \*\*\*", raw, re.I)
    body = raw[start.end(): end.start()] if (start and end) else raw

    # Normalize whitespace
    body = body.replace("\r", "")
    body = re.sub(r"\n{3,}", "\n\n", body)  # collapse too many newlines
    cleaned = body.strip()

    PATHS.clean_book.write_text(cleaned, encoding="utf-8")
    logging.info("Cached cleaned text at %s", PATHS.clean_book)
    return cleaned


def build_chunks(text: str) -> Tuple[List[str], List[str], List[int]]:
    parents = [text[i : i + SETTINGS.parent_chars] for i in range(0, len(text), SETTINGS.parent_chars)]

    children: List[str] = []
    mapping: List[int] = []
    for start in range(0, len(text) - SETTINGS.child_chars + 1, SETTINGS.child_stride):
        child = text[start : start + SETTINGS.child_chars]
        parent_idx = (start + SETTINGS.child_chars // 2) // SETTINGS.parent_chars
        children.append(child)
        mapping.append(min(parent_idx, len(parents) - 1))

    return parents, children, mapping


# ---------------------------------------------------------------------------
# Prepare Qdrant Index
# ---------------------------------------------------------------------------

_embedder_cache: SentenceTransformer | None = None

def get_embedder() -> SentenceTransformer:
    global _embedder_cache
    if _embedder_cache is None:
        logging.info("Loading embedder %s", SETTINGS.embed_model)
        _embedder_cache = SentenceTransformer(SETTINGS.embed_model, device=DEVICE)
    return _embedder_cache


def get_embeddings(children: Sequence[str], force: bool = False) -> np.ndarray:
    if PATHS.child_embeddings.exists() and not force:
        logging.info("Loading cached embeddings from %s", PATHS.child_embeddings)
        return np.load(PATHS.child_embeddings)

    embedder = get_embedder()
    vectors = embedder.encode(
        children,
        batch_size=64,
        show_progress_bar=True,
        convert_to_numpy=True,
        normalize_embeddings=True,
    )
    np.save(PATHS.child_embeddings, vectors)
    logging.info("Saved embeddings to %s", PATHS.child_embeddings)
    return vectors


def refresh_index(embeddings: np.ndarray, mapping: Sequence[int], force: bool = False) -> QdrantClient:
    if len(mapping) != len(embeddings):
        raise ValueError("Mapping and embeddings length mismatch")

    client = QdrantClient(path=str(PATHS.qdrant), prefer_grpc=False)
    collection = SETTINGS.collection

    def needs_refresh() -> bool:
        if force or embeddings.size == 0:
            return True
        try:
            info = client.get_collection(collection)
        except Exception:
            return True
        try:
            count = client.count(collection, exact=False).count
        except Exception:
            return True
        if count != len(embeddings):
            return True
        existing_dim = None
        config = getattr(info, "config", None)
        params = getattr(config, "params", None)
        vectors_conf = getattr(params, "vectors", None)
        if isinstance(vectors_conf, qdrant_models.VectorParams):
            existing_dim = vectors_conf.size
        elif isinstance(vectors_conf, dict):
            first = next(iter(vectors_conf.values()), None)
            if isinstance(first, qdrant_models.VectorParams):
                existing_dim = first.size
        target_dim = embeddings.shape[1] if embeddings.ndim == 2 else None
        if existing_dim is not None and target_dim is not None and existing_dim != target_dim:
            return True
        return False

    if not needs_refresh():
        logging.info("Reusing existing Qdrant collection %s", collection)
        return client

    existing = {coll.name for coll in client.get_collections().collections}
    if collection in existing:
        logging.info("Removing existing collection %s", collection)
        client.delete_collection(collection)

    vector_size = embeddings.shape[1] if embeddings.ndim == 2 else len(embeddings)
    client.create_collection(
        collection,
        vectors_config=qdrant_models.VectorParams(size=vector_size, distance=qdrant_models.Distance.COSINE),
        optimizers_config=qdrant_models.OptimizersConfigDiff(memmap_threshold=10000),
    )

    total = len(embeddings)
    batch_size = 2048
    for start in range(0, total, batch_size):
        end = min(total, start + batch_size)
        points = [
            qdrant_models.PointStruct(
                id=i,
                vector=embeddings[i].tolist(),
                payload={"child_id": i, "parent_id": int(mapping[i])},
            )
            for i in range(start, end)
        ]
        wait_flag = end == total
        logging.info("Uploading Qdrant points %d-%d", start, end - 1)
        client.upsert(collection, points, wait=wait_flag)

    return client


# ---------------------------------------------------------------------------
# Retrival
# ---------------------------------------------------------------------------
_reranker_cache: CrossEncoder | None = None

def get_reranker() -> CrossEncoder | None:
    model_name = SETTINGS.rerank_model
    if not model_name:
        return None
    global _reranker_cache
    if _reranker_cache is None:
        logging.info("Loading reranker %s", model_name)
        _reranker_cache = CrossEncoder(model_name, device=DEVICE)
    return _reranker_cache


def retrieve(question: str, parents: Sequence[str], index: QdrantClient) -> Tuple[str, List[Dict[str, Any]]]:
    embedder = get_embedder()
    query_vec = embedder.encode(question, convert_to_numpy=True, normalize_embeddings=True)
    hits = index.search(SETTINGS.collection, query_vec.tolist(), limit=min(SETTINGS.top_k * 3, 30))

    seen: set[int] = set()
    selected: List[Tuple[int, float]] = []
    for hit in hits:
        parent_id = int(hit.payload.get("parent_id", hit.payload.get("child_id", 0)))
        if parent_id >= len(parents) or parent_id in seen:
            continue
        seen.add(parent_id)
        selected.append((parent_id, hit.score))

    selected.sort(key=lambda item: item[1], reverse=True)
    embedding_scores: Dict[int, float] = {pid: float(score) for pid, score in selected}

    reranked: List[Tuple[int, float]] | None = None
    reranker = get_reranker()
    if reranker and selected:
        max_candidates = max(SETTINGS.top_k, SETTINGS.rerank_max_candidates)
        candidate_ids = [pid for pid, _ in selected[: max_candidates]]
        pairs = [(question, parents[pid]) for pid in candidate_ids]
        try:
            scores = reranker.predict(pairs, convert_to_tensor=False)
            reranked = list(zip(candidate_ids, map(float, scores)))
            reranked.sort(key=lambda item: item[1], reverse=True)
        except Exception as exc:
            logging.warning("Reranker failed, falling back to embedding scores: %s", exc)

    ranking = reranked if reranked is not None else selected
    top = ranking[: SETTINGS.top_k]

    passages: List[str] = []
    passage_details: List[Dict[str, Any]] = []
    for order, (pid, score) in enumerate(top, start=1):
        text = parents[pid].strip()
        passages.append(f"[Passage {order}]\n{text}")
        detail: Dict[str, Any] = {
            "order": order,
            "parent_id": int(pid),
            "embedding_score": embedding_scores.get(pid),
            "rerank_score": float(score) if reranked is not None else None,
            "final_score": float(score) if reranked is not None else embedding_scores.get(pid),
            "text": text,
        }
        passage_details.append(detail)

    context = "\n\n".join(passages)[: SETTINGS.max_context_chars]
    return context, passage_details


# ---------------------------------------------------------------------------
# LLM & Generation
# ---------------------------------------------------------------------------

_llm_cache: Tuple[AutoTokenizer, AutoModelForCausalLM] | None = None

def get_llm() -> Tuple[AutoTokenizer, AutoModelForCausalLM]:
    global _llm_cache
    if _llm_cache is not None:
        return _llm_cache
    try:
        logging.info("Loading LLM %s", SETTINGS.llm_model)
        tokenizer = AutoTokenizer.from_pretrained(SETTINGS.llm_model)
        model = AutoModelForCausalLM.from_pretrained(SETTINGS.llm_model, device_map=DEVICE, torch_dtype="auto")
    except Exception as exc:
        raise RuntimeError(f"Failed to load model {SETTINGS.llm_model}") from exc
    model.eval()
    _llm_cache = (tokenizer, model)
    return _llm_cache


def generate(prompt: str, max_new_tokens: int = 80) -> str:
    tokenizer, model = get_llm()
    try:
        encoded = tokenizer(prompt, return_tensors="pt", truncation=True, max_length=1024).to(model.device)
        output = model.generate(**encoded, max_new_tokens=max_new_tokens, do_sample=False)
        completion = tokenizer.decode(output[0][encoded["input_ids"].shape[1] :], skip_special_tokens=True)
        return completion.strip()
    except Exception as exc:
        logging.error("Generation failed: %s", exc)
        return "Error generating response."


# ---------------------------------------------------------------------------
# Evaluation (NarrativeQA + Metrics)
# ---------------------------------------------------------------------------

_bleu_metric_cache: Any | None = None
_rouge_metric_cache: Any | None = None

def _get_bleu_metric():
    global _bleu_metric_cache
    if _bleu_metric_cache is None:
        logging.info("Loading BLEU metric")
        _bleu_metric_cache = load_metric("bleu")
    return _bleu_metric_cache


def _get_rouge_metric():
    global _rouge_metric_cache
    if _rouge_metric_cache is None:
        logging.info("Loading ROUGE metric")
        _rouge_metric_cache = load_metric("rouge")
    return _rouge_metric_cache


def _narrativeqa_matches(row: dict, target: str) -> bool:
    url = row.get("document", {}).get("url", "")
    if not isinstance(url, str):
        return False
    return f"{target}" in url


def load_narrativeqa() -> List[dict]:
    logging.info("Fetching NarrativeQA test split")
    dataset = load_dataset("deepmind/narrativeqa", split="test")
    target = str(SETTINGS.gutenberg_id)

    cpu_count = os.cpu_count() or 1
    num_proc = min(8, cpu_count)
    filter_kwargs: Dict[str, Any] = {"fn_kwargs": {"target": target}}
    if num_proc > 1:
        filter_kwargs["num_proc"] = num_proc

    filtered = dataset.filter(_narrativeqa_matches, **filter_kwargs)

    keep_columns = {"question", "answers", "document"}
    drop_columns = [col for col in filtered.column_names if col not in keep_columns]
    if drop_columns:
        filtered = filtered.remove_columns(drop_columns)

    examples = filtered.to_list()
    logging.info("Filtered NarrativeQA size: %d", len(examples))
    return examples


_IDK_VARIANTS = ("i don't know", "i dont know", "i do not know")

def _post_process_prediction(answer: str) -> str:
    stripped = answer.strip()
    if not stripped:
        return stripped
    sentences = [part.strip() for part in re.split(r"(?<=[.!?])\s+|\n+", stripped) if part.strip()]
    if not sentences:
        return stripped
    cleaned: List[str] = []
    idk_used = False
    for sentence in sentences:
        normalized = sentence.lower()
        if any(variant in normalized for variant in _IDK_VARIANTS):
            if idk_used:
                continue
            idk_used = True
            cleaned.append("I don't know based on the provided context.")
        else:
            cleaned.append(sentence)
    if not cleaned:
        return "I don't know based on the provided context."
    return " ".join(cleaned)


def compute_metrics(preds: Sequence[str], refs: Sequence[str]) -> Dict[str, float]:
    if not preds or not refs:
        return {"bleu4": 0.0, "rougeL": 0.0}
    bleu_metric = _get_bleu_metric()
    rouge_metric = _get_rouge_metric()
    try:
        bleu = bleu_metric.compute(predictions=list(preds), references=[[r] for r in refs]).get("bleu", 0.0)
    except Exception as exc:
        logging.warning("BLEU scoring failed: %s", exc)
        bleu = 0.0
    try:
        rouge_val = rouge_metric.compute(predictions=list(preds), references=list(refs))["rougeL"]
        rouge = rouge_val.mid.fmeasure if hasattr(rouge_val, "mid") else float(rouge_val)
    except Exception as exc:
        logging.warning("ROUGE scoring failed: %s", exc)
        rouge = 0.0
    return {"bleu4": bleu, "rougeL": rouge}


# ---------------------------------------------------------------------------
# Baseline Execution
# ---------------------------------------------------------------------------

def run_baseline(examples: Sequence[dict]) -> Tuple[List[str], List[str]]:
    predictions: List[str] = []
    references: List[str] = []
    for row in tqdm(examples, desc="Baseline"):
        question = row["question"]["text"]
        reference = row["answers"][0]["text"]
        prompt = f"{question}\nAnswer:"
        prediction = generate(prompt)
        predictions.append(prediction)
        references.append(reference)
    return predictions, references


def stage_baseline(examples: Sequence[dict]) -> Dict[str, float]:
    preds, refs = run_baseline(examples)
    PATHS.baseline_preds.write_text(json.dumps(preds, indent=2), encoding="utf-8")
    metrics = compute_metrics(preds, refs)
    logging.info("Baseline metrics: %s", metrics)
    return metrics


# ---------------------------------------------------------------------------
# RAG Execution
# ---------------------------------------------------------------------------

def run_rag(examples: Sequence[dict], parents: Sequence[str], mapping: Sequence[int], index: QdrantClient) -> Tuple[List[str], List[str], List[dict]]:
    predictions: List[str] = []
    references: List[str] = []
    details: List[dict] = []
    for row in tqdm(examples, desc="RAG"):
        question = row["question"]["text"]
        reference = row["answers"][0]["text"]
        context, passage_details = retrieve(question, parents, index)
        prompt = (
            f"You are an expert on {SETTINGS.title}.\n"
            "Answer using only the context passages provided. "
            "Infer when possible, otherwise reply exactly once with the phrase "
            "'I don't know based on the provided context.' Do not repeat yourself.\n\n"
            f"Context:\n{context}\n\nQuestion: {question}\nAnswer:"
        )
        raw_prediction = generate(prompt)
        prediction = _post_process_prediction(raw_prediction)
        predictions.append(prediction)
        references.append(reference)
        details.append({
            "question": question,
            "reference": reference,
            "prediction": prediction,
            "raw_prediction": raw_prediction,
            "context_length": len(context),
            "retrieved_passages": passage_details,
        })
    return predictions, references, details


def stage_rag(examples: Sequence[dict]) -> Dict[str, float]:
    text = fetch_and_clean_book()
    parents, children, mapping = build_chunks(text)
    embeddings = get_embeddings(children)
    client = refresh_index(embeddings, mapping)
    preds, refs, details = run_rag(examples, parents, mapping, client)
    client.close()
    PATHS.rag_preds.write_text(json.dumps(preds, indent=2), encoding="utf-8")
    PATHS.rag_details.write_text(json.dumps(details, indent=2), encoding="utf-8")
    metrics = compute_metrics(preds, refs)
    logging.info("RAG metrics: %s", metrics)
    return metrics


# ---------------------------------------------------------------------------
# Orchestration
# ---------------------------------------------------------------------------

def stage_download() -> None:
    fetch_and_clean_book()


def stage_index() -> None:
    text = fetch_and_clean_book()
    parents, children, mapping = build_chunks(text)
    embeddings = get_embeddings(children)
    client = refresh_index(embeddings, mapping)
    client.close()
    logging.info("Index ready with %d parents and %d children", len(parents), len(children))


def run_pipeline(phase: str) -> None:
    prepare_environment()
    if phase in {"download", "all"}:
        stage_download()
    if phase in {"index", "all"}:
        stage_index()
    if phase not in {"baseline", "rag", "all"}:
        return
    examples = load_narrativeqa()
    baseline_metrics = None
    rag_metrics = None
    if phase in {"baseline", "all"}:
        baseline_metrics = stage_baseline(examples)
    if phase in {"rag", "all"}:
        rag_metrics = stage_rag(examples)
    if phase == "all":
        summary = {"baseline": baseline_metrics, "rag": rag_metrics}
        PATHS.metrics.write_text(json.dumps(summary, indent=2), encoding="utf-8")
        logging.info("Stored metrics at %s", PATHS.metrics)


# ---------------------------------------------------------------------------
# CLI entry
# ---------------------------------------------------------------------------

def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Run RAG pipeline stages")
    parser.add_argument("--phase", choices=["download", "index", "baseline", "rag", "all"], default="all")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    run_pipeline(args.phase)


if __name__ == "__main__":
    main()
