# Report: Finetuning `gemma-3-1b-it` with PEFT Techniques

## 1. Introduction

The objective of this project was to evaluate two **Parameter-Efficient Fine-Tuning (PEFT)** techniques—**QLoRA** and **LoRA**—on the base language model **`google/gemma-3-1b-it`**. The focus was on comparing their **performance (BLEU-4, ROUGE-L)**, **resource usage (GPU memory, time)**, and exploring potential generalization and hybridization opportunities.

---

## 2. Approach & Methodology

### Base Model
- **Model:** `google/gemma-3-1b-it`  
- **Rationale:** Compact instruction-following model suitable for constrained environments.

### Datasets
We used a combined dataset sampled from three high-quality sources:
- **Alpaca** – general instruction following.
- **Tulu v2 SFT Mixture** – diverse instructions (chat, reasoning, coding).
- **Ultrachat 200k** – multi-turn conversational data.

**Sampling Strategy:**
- **5,000 training samples** per dataset.
- **2,000 test samples** per dataset.
- **Final sets:** 15,000 training samples, 6,000 test samples.

### Preprocessing
All samples were normalized into a unified instruction-response format:
```text
Instruction:
{instruction}

Input:
{input}

Response:
{response}
```
### Techniques Compared
1. **QLoRA (Quantized LoRA):**
   - Loads the base model in **4-bit quantization** using `bitsandbytes`.
   - Trains lightweight **LoRA adapters** on top.
   - **Efficiency:** Significant GPU memory reduction, enabling large models on limited hardware.

2. **LoRA (Low-Rank Adaptation):**
   - Keeps the base model **in full precision** (e.g., FP16 or BF16).
   - Injects **low-rank trainable matrices** into the model’s weight updates.
   - **Efficiency:** Reduces the number of trainable parameters while maintaining model accuracy, enabling faster fine-tuning compared to full-model training.

Both used identical hyperparameters (epochs, LR, batch size) for a **fair comparison**.  
- **Epochs:** 1  
- **Learning Rate (LR):** 2e-4  
- **Batch Size:** 8  

---

## 3. Implementation Details

- **Frameworks:** Hugging Face `transformers`, `trl.SFTTrainer`, `peft`, `bitsandbytes`, `datasets`.
- **Environment Variables:** Hugging Face authentication via `.env` file (`HF_TOKEN`).
- **Reproducibility:** Fixed random seed (`42`).
- **Monitoring:** `torch.cuda.max_memory_reserved()` was used for memory peak measurement.

---

## 4. Results & Discussion

### Evaluation Metrics
- **BLEU-4:** Precision on generated n-grams.
- **ROUGE-L:** Recall via longest common subsequence.
- **Baseline:** Raw `gemma-3-1b-it` before finetuning.

### Performance Table

## 📊 Performance Table

| Technique | BLEU-4 (Before) | BLEU-4 (After) | ROUGE-L (Before) | ROUGE-L (After) | Peak Memory (GB) | Training Time (Hrs) |
|-----------|-----------------|----------------|------------------|-----------------|------------------|---------------------|
| QLoRA     | 0.024           | 0.105          | 0.145            | 0.194        | 5.7              | 0.67                |
| LoRA      | 0.024           | 0.113        | 0.145            | 0.212           | 7.1              | 0.67                |

---


### Observations
Both PEFT techniques clearly enhanced the model’s performance compared to the baseline. **LoRA outperformed QLoRA** on both **BLEU-4 (+6.7% relative improvement)** and **ROUGE-L (+10.4% relative improvement)**. This indicates that LoRA’s more expressive adaptation delivers stronger accuracy gains, while QLoRA’s main advantage lies in **memory efficiency**. In practice, this highlights a **trade-off between performance and resource usage**: LoRA is preferable when slightly more GPU memory is available, whereas QLoRA is optimal for constrained environments.



### Example Generations 

---

## Question 1
**Give three tips for staying healthy.**

### Base Model
Three tips for staying healthy are:  
1. Eat a balanced diet.  
2. Exercise regularly.  
3. Get enough sleep.

### QLoRA Model
To maintain good health, here are three practical tips:  
- **Nutrition**: Eat a variety of fruits, vegetables, lean proteins, and whole grains.  
- **Physical Activity**: Aim for at least 30 minutes of moderate exercise most days.  
- **Rest**: Prioritize sleep and manage stress to support mental and physical well-being.

### LoRA Model
Here are three well-rounded strategies for staying healthy:  
- **Balanced Diet**: Focus on nutrient-dense foods, limit processed sugars, and stay hydrated.  
- **Regular Movement**: Incorporate exercise into daily routines—whether walking, cycling, or structured workouts.  
- **Healthy Lifestyle Habits**: Maintain consistent sleep, reduce stress through mindfulness or hobbies, and avoid smoking or excessive alcohol.  

These combined habits promote long-term wellness and resilience.

---

## Question 2
**Explain what an API is.**

### Base Model
An API is a set of rules that allows different software programs to talk to each other.  
It defines how requests and responses should be made between them.

### QLoRA Model
An API, or **Application Programming Interface**, is like a bridge that lets one software system interact with another.  

- It defines **methods and rules** for sending requests and receiving responses.  
- Example: A weather app uses an API to get live weather data from a server.  
- APIs simplify development by providing reusable building blocks instead of coding everything from scratch.

### LoRA Model
An **API (Application Programming Interface)** is a standardized way for different software applications to communicate.  

- **What it does**: Defines clear rules for exchanging data, like what information is needed, in what format, and what the response will look like.  
- **How it’s used**: Developers use APIs to connect services—for example, payment gateways, social media logins, or mapping tools.  
- **Why it matters**: APIs enable modular, scalable, and interoperable systems, making modern software ecosystems possible.  

In short, APIs are the "contracts" that allow apps and services to integrate seamlessly.

---

---

## 5. Proposed Hybrid Approach  
**Hybrid: LoRA + QLoRA**  

**Design:** Combine **LoRA adapters** (low-rank fine-tuning) with a **QLoRA-quantized base model**. LoRA handles efficient adapter injection, while QLoRA reduces memory usage through 4-bit quantization.  

**Rationale:**  
- **Performance:** Merges LoRA’s lightweight adaptation with QLoRA’s efficiency, potentially achieving strong downstream results.  
- **Resource Use:** QLoRA ensures a small GPU footprint, while LoRA adapters minimize the number of trainable parameters.  
- **Generalization:** Blending them can preserve task adaptability from LoRA while keeping training feasible on limited hardware.  

---

## 6. Conclusion  
- **LoRA:** Highly effective for reducing the number of trainable parameters, making fine-tuning feasible even on modest hardware. Strong for transfer across tasks.  
- **QLoRA:** Extends LoRA by adding quantization, drastically lowering GPU memory needs while maintaining performance.  
- **Together:** They represent complementary approaches — LoRA providing parameter efficiency, QLoRA providing memory efficiency. Their combination motivates further hybrid explorations.  
- **Future Work:** Run extended training epochs, evaluate scaling to larger multi-domain datasets, and experimentally validate LoRA + QLoRA hybridization.  

