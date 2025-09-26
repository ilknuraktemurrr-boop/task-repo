# Gemma-3-1B PEFT Toolkit

This repository provides a **training, evaluation, and benchmarking pipeline** for fine-tuning [Google Gemma-3-1B-IT](https://huggingface.co/google/gemma-3-1b-it) using **PEFT (Parameter-Efficient Fine-Tuning)** techniques, specifically **QLoRA** and **LoRA**.  
The toolkit includes dataset preparation, LoRA/QLoRA/ integration, training with Hugging Face’s `trl` library, and evaluation with **BLEU-4** and **ROUGE-L** metrics.

---

## Features

- **Dataset preparation** from multiple instruction-tuning datasets (`alpaca`, `tulu`, `ultrachat`).
- Support for **QLoRA (Quantized LoRA)** fine-tuning.
- Support for **LoRA** (Low-Rank Adaptation)
- Training loop with **SFTTrainer** from Hugging Face `trl`.
- **Evaluation pipeline** with BLEU-4 and ROUGE-L metrics.
- End-to-end CLI: prepare → train → evaluate → summarize results.
- Built-in **reproducibility** (fixed random seed).

---

## Dependencies

- `torch`  
- `transformers`  
- `datasets`  
- `trl`  
- `peft`  
- `evaluate`  
- `python-dotenv`  
- `huggingface_hub`  

Install dependencies:

```bash
pip install -r requirements.txt
```

---

## Hugging Face Authentication

You need a Hugging Face token to download models and datasets.  
Add it to a `.env` file in the project root:

```env
HF_TOKEN=your_huggingface_token
```

The script will automatically load it via `dotenv`.

---

## Project Structure

```
.
├── finetuning_rask.py            # Main script (training, evaluation, orchestration)
├── data/              # Generated datasets (train/test jsonl)
├── runs/              # Fine-tuning outputs (adapters, checkpoints)
├── reports/           # Evaluation reports
└── summary.json       # Aggregated results
```

---

## Usage

The script provides a CLI with multiple subcommands.

### 1. Prepare Datasets

```bash
python base.py prepare data/
```

This will:
- Download Alpaca, Tulu, and Ultrachat datasets.  
- Sample 5,000 train + 2,000 test examples from each.  
- Save them as `train.jsonl`, `test.jsonl`, and `manifest.json`.

---

### 2. Train (QLoRA or LoRA)

```bash
python base.py train qlora data/ outputs/
```

or

```bash
python base.py train lora data/ outputs/
```

Optional arguments:

- `--batch-size` (default: 8)  
- `--accumulation` (default: 8)  
- `--epochs` (default: 1.0)  
- `--eval-subset` (default: 1000)  
- `--learning-rate` (default: 2e-4)  

---

### 3. Evaluate a Model

```bash
python base.py evaluate outputs/qlora/adapter data/test.jsonl   --tokenizer-path outputs/qlora/tokenizer   --batch-size 8   --max-examples 500   --max-new-tokens 256   --output-dir reports/qlora
```

Outputs:

- `evaluation.json` → BLEU-4, ROUGE-L, examples.

---

### 4. Full Pipeline (Prepare → Train → Evaluate)

Run everything in one go:

```bash
python base.py full outputs/ --techniques qlora lora
```

This will:
- Prepare data (if not already done).  
- Train both QLoRA and lora.  
- Evaluate both and save reports.  
- Generate `summary.json`.  

---

## Metrics

The script reports:

- **BLEU-4**: Measures n-gram overlap with reference outputs.  
- **ROUGE-L**: Measures longest common subsequence recall/precision.  

Both are widely used in **text generation / RAG evaluation**.

---


## Notes

- Since **GaLoreConfig** could not be installed, the script fell back to **LoRA**.
- **QLoRA** requires GPUs with **4-bit quantization support** (via `bitsandbytes`).  

---

