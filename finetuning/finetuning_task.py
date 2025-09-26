import argparse
import json
import random
import time
from pathlib import Path
from typing import Dict, List, Tuple

import torch
from datasets import concatenate_datasets, load_dataset
from transformers import AutoModelForCausalLM, AutoTokenizer, BitsAndBytesConfig
from peft import (
    LoraConfig,
    PeftModel,
    get_peft_model,
    prepare_model_for_kbit_training,
)
from trl import SFTConfig, SFTTrainer
from huggingface_hub import login
from dotenv import load_dotenv
import evaluate
import os

try:
    from peft import GaLoreConfig  # type: ignore

    HAS_GALORE = True
except (ImportError, AttributeError):
    GaLoreConfig = None  # type: ignore
    HAS_GALORE = False


# Load environment variables from .env file
load_dotenv()

# Get Hugging Face token from environment
hf_token = os.getenv("HF_TOKEN")

if hf_token:
    login(token=hf_token)
else:
    print("Hugging Face token not found. Please add HF_TOKEN to your .env file.")


# ---------------------------------------------------------------------------
# Base configuration
# ---------------------------------------------------------------------------

MODEL_NAME = "google/gemma-3-1b-it"
TEMPLATE = (
    "### Instruction:\n{instruction}\n\n"
    "### Input:\n{input}\n\n"
    "### Response:\n{response}"
)
DATASETS = [
    ("tatsu-lab/alpaca", "train", "alpaca"),
    ("allenai/tulu-v2-sft-mixture", "train", "tulu"),
    ("HuggingFaceH4/ultrachat_200k", "train_sft", "ultrachat"),
]
TRAIN_SAMPLES = 5000
TEST_SAMPLES = 2000
SEED = 42


# ---------------------------------------------------------------------------
# Utils
# ---------------------------------------------------------------------------

def set_seed(seed: int = SEED) -> None:
    random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


def tokenizer() -> AutoTokenizer:
    tok = AutoTokenizer.from_pretrained(MODEL_NAME)
    if tok.pad_token is None:
        tok.pad_token = tok.eos_token
    tok.padding_side = "right"
    return tok


def chat_to_strings(messages: List[Dict[str, str]]) -> Tuple[str, str]:
    user_msgs = [m.get("content", "") for m in messages if m.get("role") != "assistant"]
    assistant_msgs = [m.get("content", "") for m in messages if m.get("role") == "assistant"]
    return "\n".join(user_msgs).strip(), "\n".join(assistant_msgs).strip()


# ---------------------------------------------------------------------------
# Data Preprocessing
# ---------------------------------------------------------------------------

def format_record(tag: str, example: Dict[str, any]) -> Dict[str, str]:
    if tag == "alpaca":
        inst = example.get("instruction", "").strip()
        inp = example.get("input", "").strip()
        resp = example.get("output", "").strip()
    else:
        inst, resp = chat_to_strings(example.get("messages", []))
        inp = ""
    return {"text": TEMPLATE.format(instruction=inst, input=inp, response=resp)}


# ---------------------------------------------------------------------------
# Datasets & Sampling
# ---------------------------------------------------------------------------

def prepare_data(output_dir: Path) -> None:
    set_seed(SEED)
    output_dir.mkdir(parents=True, exist_ok=True)

    train_parts, test_parts = [], []
    manifest_rows = []

    for hf_id, split, tag in DATASETS:
        ds = load_dataset(hf_id, split=split).shuffle(seed=SEED)
        need = TRAIN_SAMPLES + TEST_SAMPLES
        if len(ds) < need:
            raise ValueError(f"{hf_id} has {len(ds)} examples, needs {need}.")

        train_slice = ds.select(range(TRAIN_SAMPLES))
        test_slice = ds.select(range(TRAIN_SAMPLES, TRAIN_SAMPLES + TEST_SAMPLES))

        train_parts.append(train_slice.map(lambda r: format_record(tag, r), remove_columns=train_slice.column_names))
        test_parts.append(test_slice.map(lambda r: format_record(tag, r), remove_columns=test_slice.column_names))
        manifest_rows.append({"dataset": hf_id, "tag": tag, "train": TRAIN_SAMPLES, "test": TEST_SAMPLES})

    train_ds = concatenate_datasets(train_parts).shuffle(seed=SEED)
    test_ds = concatenate_datasets(test_parts).shuffle(seed=SEED)

    train_path = output_dir / "train.jsonl"
    test_path = output_dir / "test.jsonl"
    train_ds.to_json(str(train_path), orient="records", lines=True)
    test_ds.to_json(str(test_path), orient="records", lines=True)

    manifest = {
        "train_samples_per_dataset": TRAIN_SAMPLES,
        "test_samples_per_dataset": TEST_SAMPLES,
        "total_train": len(train_ds),
        "total_test": len(test_ds),
        "seed": SEED,
        "datasets": manifest_rows,
    }
    (output_dir / "manifest.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    print(f"Prepared datasets under {output_dir}")


def load_json(path: Path):
    return load_dataset("json", data_files=str(path), split="train")


# ---------------------------------------------------------------------------
# Finetuning
# ---------------------------------------------------------------------------

LORA_R = 64
LORA_ALPHA = 16
LORA_DROPOUT = 0.05
LORA_TARGET_MODULES = ["q_proj", "k_proj", "v_proj", "o_proj"]
LORA_BIAS = "none"


def build_lora_full_precision() -> Tuple[torch.nn.Module, LoraConfig]:
    use_gpu = torch.cuda.is_available()
    dtype = torch.float16 if use_gpu else torch.float32
    kwargs: Dict[str, any] = {"torch_dtype": dtype}
    if use_gpu:
        kwargs["device_map"] = "auto"
    model = AutoModelForCausalLM.from_pretrained(MODEL_NAME, **kwargs)
    lora_cfg = LoraConfig(
        r=LORA_R,
        lora_alpha=LORA_ALPHA,
        lora_dropout=LORA_DROPOUT,
        bias=LORA_BIAS,
        task_type="CAUSAL_LM",
        target_modules=LORA_TARGET_MODULES,
    )
    model = get_peft_model(model, lora_cfg)
    return model, lora_cfg


def build_qlora() -> Tuple[torch.nn.Module, LoraConfig]:
    try:
        qconfig = BitsAndBytesConfig(
            load_in_4bit=True,
            bnb_4bit_use_double_quant=True,
            bnb_4bit_quant_type="nf4",
            bnb_4bit_compute_dtype=torch.float16,
        )
        model = AutoModelForCausalLM.from_pretrained(MODEL_NAME, device_map="auto", quantization_config=qconfig)
        model = prepare_model_for_kbit_training(model)
        lora_cfg = LoraConfig(
            r=LORA_R,
            lora_alpha=LORA_ALPHA,
            lora_dropout=LORA_DROPOUT,
            bias=LORA_BIAS,
            task_type="CAUSAL_LM",
            target_modules=LORA_TARGET_MODULES,
        )
        model = get_peft_model(model, lora_cfg)
        return model, lora_cfg
    except Exception as err:
        print("QLoRA 4-bit setup failed; falling back to full-precision LoRA."
              f"\nReason: {err}")
        return build_lora_full_precision()


def build_galore() -> Tuple[torch.nn.Module, LoraConfig]:
    base = AutoModelForCausalLM.from_pretrained(MODEL_NAME, device_map="auto", torch_dtype=torch.float16)
    if HAS_GALORE and GaLoreConfig is not None:
        galore_cfg = GaLoreConfig(rank=LORA_R, proj_type="gated", beta1=0.85, beta2=0.95)  # type: ignore
        model = get_peft_model(base, galore_cfg)
        return model, galore_cfg  # type: ignore
    print("GaLoreConfig not available, using LoRA fallback.")
    fallback = LoraConfig(
        r=LORA_R,
        lora_alpha=LORA_ALPHA,
        lora_dropout=LORA_DROPOUT,
        bias=LORA_BIAS,
        task_type="CAUSAL_LM",
        target_modules=LORA_TARGET_MODULES,
    )
    model = get_peft_model(base, fallback)
    return model, fallback


def train_technique(
    technique: str,
    data_dir: Path,
    output_dir: Path,
    batch_size: int = 4,
    accumulation: int = 8,
    epochs: float = 1.0,
    eval_subset: int = 1000,
    lr: float = 2e-4,
) -> Dict[str, float]:
    tok = tokenizer()
    train_dataset = load_json(data_dir / "train.jsonl")
    eval_dataset = load_json(data_dir / "test.jsonl")
    if eval_subset and len(eval_dataset) > eval_subset:
        eval_dataset = eval_dataset.select(range(eval_subset))

    if technique == "qlora":
        model, peft_cfg = build_qlora()
    elif technique == "galore":
        model, peft_cfg = build_galore()
    else:
        raise ValueError("Technique must be 'qlora' or 'galore'")

    device_map = "auto" if torch.cuda.is_available() else None
    dtype = torch.float16 if torch.cuda.is_available() else torch.float32
    sft_args = SFTConfig(
        output_dir=str(output_dir / "checkpoints"),
        per_device_train_batch_size=batch_size,
        gradient_accumulation_steps=accumulation,
        num_train_epochs=epochs,
        learning_rate=lr,
        fp16=torch.cuda.is_available(),
        bf16=False,
        logging_steps=50,
        save_strategy="epoch",
        report_to=[],
        dataset_text_field="text",
        max_length=2048,
        model_init_kwargs={"device_map": device_map, "dtype": dtype},
        deepspeed=None,
    )

    trainer = SFTTrainer(
        model=model,
        args=sft_args,
        train_dataset=train_dataset,
        eval_dataset=eval_dataset,
        processing_class=tok,
        peft_config=peft_cfg,
    )

    if torch.cuda.is_available():
        torch.cuda.empty_cache()
        torch.cuda.reset_peak_memory_stats()

    print(f"Training {technique}...")
    start = time.time()
    trainer.train()
    duration = (time.time() - start) / 3600

    peak_mem = 0.0
    if torch.cuda.is_available():
        peak_mem = torch.cuda.max_memory_reserved() / (1024 ** 3)
        torch.cuda.empty_cache()

    adapter_dir = output_dir / "adapter"
    tok_dir = output_dir / "tokenizer"
    adapter_dir.mkdir(parents=True, exist_ok=True)
    tok_dir.mkdir(parents=True, exist_ok=True)
    trainer.model.save_pretrained(str(adapter_dir))
    tok.save_pretrained(str(tok_dir))

    return {
        "training_time_h": duration,
        "peak_memory_gb": peak_mem,
        "adapter_path": str(adapter_dir),
        "tokenizer_path": str(tok_dir),
    }


# ---------------------------------------------------------------------------
# Evaluation
# ---------------------------------------------------------------------------

def split_prompt(text: str) -> Tuple[str, str]:
    marker = "### Response:"
    if marker not in text:
        return text, ""
    idx = text.index(marker)
    return text[: idx + len(marker)], text[idx + len(marker):].strip()


def load_model_for_eval(model_path: str, tok_path: str | None = None) -> Tuple[AutoTokenizer, torch.nn.Module]:
    tok = AutoTokenizer.from_pretrained(tok_path or MODEL_NAME)
    if tok.pad_token is None:
        tok.pad_token = tok.eos_token
    tok.padding_side = "right"

    adapter_config = Path(model_path) / "adapter_config.json"
    if adapter_config.exists():
        base = AutoModelForCausalLM.from_pretrained(MODEL_NAME, device_map="auto", torch_dtype=torch.float16)
        model = PeftModel.from_pretrained(base, model_path)
    else:
        model = AutoModelForCausalLM.from_pretrained(model_path, device_map="auto", torch_dtype=torch.float16)
    model.eval()
    return tok, model


def evaluate_model(
    model_path: str,
    dataset_path: Path,
    tokenizer_path: str | None = None,
    batch_size: int = 8,
    max_examples: int | None = 1000,
    max_new_tokens: int = 256,
) -> Dict[str, any]:
    tok, model = load_model_for_eval(model_path, tokenizer_path)
    ds = load_json(dataset_path)
    if max_examples is not None and len(ds) > max_examples:
        ds = ds.select(range(max_examples))

    prompts, references = [], []
    for rec in ds:
        prompt, response = split_prompt(rec["text"])
        prompts.append(prompt)
        references.append(response)

    predictions: List[str] = []
    for i in range(0, len(prompts), batch_size):
        batch = prompts[i: i + batch_size]
        inputs = tok(batch, return_tensors="pt", padding=True, truncation=True)
        inputs = {k: v.to(model.device) for k, v in inputs.items()}
        with torch.no_grad():
            out = model.generate(
                **inputs,
                max_new_tokens=max_new_tokens,
                do_sample=False,
                pad_token_id=tok.pad_token_id,
                eos_token_id=tok.eos_token_id,
            )
        decoded = tok.batch_decode(out[:, inputs["input_ids"].shape[1]:], skip_special_tokens=True)
        predictions.extend(decoded)

    bleu_metric = evaluate.load("bleu")
    rouge_metric = evaluate.load("rouge")
    bleu = bleu_metric.compute(predictions=predictions, references=[[r] for r in references])["bleu"]
    rouge = rouge_metric.compute(predictions=predictions, references=references, rouge_types=["rougeL"])["rougeL"]

    examples = []
    for idx in range(min(5, len(predictions))):
        examples.append(
            {
                "prompt": prompts[idx],
                "reference": references[idx],
                "prediction": predictions[idx],
            }
        )

    return {"BLEU-4": bleu, "ROUGE-L": rouge, "examples": examples}


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------

def cmd_prepare(args: argparse.Namespace) -> None:
    prepare_data(Path(args.output_dir))


def cmd_train(args: argparse.Namespace) -> None:
    data_dir = Path(args.data_dir)
    out_dir = Path(args.output_dir) / args.technique
    out_dir.mkdir(parents=True, exist_ok=True)

    stats = train_technique(
        technique=args.technique,
        data_dir=data_dir,
        output_dir=out_dir,
        batch_size=args.batch_size,
        accumulation=args.accumulation,
        epochs=args.epochs,
        eval_subset=args.eval_subset,
        lr=args.learning_rate,
    )

    (out_dir / "training.json").write_text(json.dumps(stats, indent=2), encoding="utf-8")
    print(json.dumps(stats, indent=2))


def cmd_eval(args: argparse.Namespace) -> None:
    results = evaluate_model(
        model_path=args.model_path,
        dataset_path=Path(args.test_file),
        tokenizer_path=args.tokenizer_path,
        batch_size=args.batch_size,
        max_examples=args.max_examples,
        max_new_tokens=args.max_new_tokens,
    )

    if args.output_dir:
        out = Path(args.output_dir)
        out.mkdir(parents=True, exist_ok=True)
        (out / "evaluation.json").write_text(json.dumps(results, indent=2), encoding="utf-8")
    print(json.dumps({k: v for k, v in results.items() if k != "examples"}, indent=2))


def cmd_full(args: argparse.Namespace) -> None:
    root = Path(args.output_dir)
    data_dir = root / "data"
    run_dir = root / "runs"
    report_dir = root / "reports"

    if not args.skip_prepare or not (data_dir / "train.jsonl").exists():
        prepare_data(data_dir)
    else:
        print(f"Using datasets from {data_dir}")

    test_file = data_dir / "test.jsonl"
    baseline = evaluate_model(MODEL_NAME, test_file, tokenizer_path=MODEL_NAME, max_examples=args.eval_max_examples)

    summary = []
    for technique in args.techniques:
        print(f"=== Running {technique} ===")
        stats = train_technique(
            technique=technique,
            data_dir=data_dir,
            output_dir=run_dir / technique,
            batch_size=args.batch_size,
            accumulation=args.accumulation,
            epochs=args.epochs,
            eval_subset=args.eval_subset,
            lr=args.learning_rate,
        )

        eval_result = evaluate_model(
            model_path=stats["adapter_path"],
            tokenizer_path=stats["tokenizer_path"],
            dataset_path=test_file,
            max_examples=args.eval_max_examples,
            max_new_tokens=args.max_new_tokens,
        )

        report_path = report_dir / technique
        report_path.mkdir(parents=True, exist_ok=True)
        (report_path / "evaluation.json").write_text(json.dumps(eval_result, indent=2), encoding="utf-8")
        summary.append(
            {
                "technique": technique,
                "BLEU-4 before": baseline["BLEU-4"],
                "BLEU-4 after": eval_result["BLEU-4"],
                "ROUGE-L before": baseline["ROUGE-L"],
                "ROUGE-L after": eval_result["ROUGE-L"],
                "peak_memory_gb": stats["peak_memory_gb"],
                "training_time_h": stats["training_time_h"],
            }
        )

    (root / "summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(json.dumps(summary, indent=2))


def add_training_args(parser: argparse.ArgumentParser) -> None:
    parser.add_argument("--batch-size", type=int, default=4)
    parser.add_argument("--accumulation", type=int, default=8)
    parser.add_argument("--epochs", type=float, default=1.0)
    parser.add_argument("--eval-subset", type=int, default=1000)
    parser.add_argument("--learning-rate", type=float, default=2e-4)


def add_evaluation_args(parser: argparse.ArgumentParser, include_output: bool = False) -> None:
    parser.add_argument("--tokenizer-path", default=None)
    parser.add_argument("--batch-size", type=int, default=8)
    parser.add_argument("--max-examples", type=int, default=1000)
    parser.add_argument("--max-new-tokens", type=int, default=256)
    if include_output:
        parser.add_argument("--output-dir", default=None)


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Gemma-3-1B PEFT toolkit")
    sub = parser.add_subparsers(dest="command", required=True)

    prep = sub.add_parser("prepare", help="Build train/test JSONL files")
    prep.add_argument("output_dir")
    prep.set_defaults(func=cmd_prepare)

    train = sub.add_parser("train", help="Fine-tune with QLoRA or GaLore")
    train.add_argument("technique", choices=["qlora", "galore"])
    train.add_argument("data_dir")
    train.add_argument("output_dir")
    add_training_args(train)
    train.set_defaults(func=cmd_train)

    evaluate_cmd = sub.add_parser("evaluate", help="Evaluate a model on test set")
    evaluate_cmd.add_argument("model_path")
    evaluate_cmd.add_argument("test_file")
    add_evaluation_args(evaluate_cmd, include_output=True)
    evaluate_cmd.set_defaults(func=cmd_eval)

    full = sub.add_parser("full", help="Run prepare + both trainings + evaluation")
    full.add_argument("output_dir")
    full.add_argument("--techniques", nargs="+", default=["qlora", "galore"], choices=["qlora", "galore"])
    full.add_argument("--skip-prepare", action="store_true")
    add_training_args(full)
    full.add_argument("--eval-max-examples", type=int, default=1000)
    full.add_argument("--max-new-tokens", type=int, default=256)
    full.set_defaults(func=cmd_full)

    return parser


def main() -> None:
    parser = build_parser()
    args = parser.parse_args()
    args.func(args)


if __name__ == "__main__":
    main()
