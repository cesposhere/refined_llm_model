# From-Scratch Transformer LM (1.75M Params)

A custom GPT language model built and trained from scratch in PyTorch on a mixed English/Hindi corpus, constrained to **< 2M parameters** and **2,000 training steps**, optimizing for **Bits-Per-Byte (BPB)**. Upgraded with KV-cached autoregressive decoding, fused SDPA benchmarking, and controlled normalization/precision ablations.

## Architecture & Tokenizer

* **Model (`starter/model.py`):** 5-layer, 5-head pre-norm GPT (`n_embd=160`, `block_size=256`, `dropout=0.05`, GELU MLP, tied embedding/LM-head weights) — **1,751,520 parameters**.
* **Custom BPE Tokenizer (`starter/tokenizer.py`):** Pure-Python Byte-Pair Encoding (`vocab_size=1024`: 256 bytes + 768 merges) with O(1) regex word-level caching, compressing the 7.3M-byte corpus by ~46%.
* **Training Loop (`starter/train.py`):** AdamW with weight-decay grouping, cosine LR warmup/decay, gradient clipping, manual tensor slicing (bypassing Windows `DataLoader` `spawn` deadlocks), and configurable `--norm` (`layernorm`/`rmsnorm`), `--precision` (`fp32`/`fp16`/`bf16`), and `--device`.

## Baseline Results (2,000 Steps)

| Run | Configuration | Params | Dev BPB (`dev_eval.txt`) |
| :--- | :--- | ---: | ---: |
| **Baseline** | Byte-level starter GPT | — | `2.3200` |
| **Final (`ckpt.pt`)** | Custom BPE (1,024) + 5L / 5H / 160d GPT | `1,751,520` | **`2.0931`** |

---

## Upgrade 2: Inference & Systems Benchmarks

### 1. KV-Cache Verification & Decode Speedup (`starter/test_kv_cache.py`)
* **Parity Check:** Greedy-decoded tokens match 100% against the non-cached full forward pass (`prompt=64`, `gen=128`).
* **Max Logit Drift:** `1.14e-05` in FP32 (`sGEMM` prefill vs. `sGEMV` decode accumulation across 5 layers); **`1.95e-14` in FP64** (exact numerical parity).
* **Decode Speedup (CPU):** **`2.40x`** faster (`18.4` → `44.3` tokens/sec).

### 2. SDPA vs. Manual Attention (`starter/bench_sdpa.py`)
Benchmarked on **NVIDIA Tesla T4** (`torch.float16`, `batch_size=16`, `iters=50`):

| Seq Len | Manual (tok/s) | SDPA (tok/s) | Speedup | Manual VRAM | SDPA VRAM | Memory Drop |
|--------:|---------------:|-------------:|--------:|------------:|----------:|------------:|
| 128     | 4,352,552.3    | 13,471,119.4 | **`3.09x`** | 17.09 MB | 12.07 MB | **`-29.4%`** |
| 256     | 5,485,983.5    | 22,725,323.3 | **`4.14x`** | 36.51 MB | 16.45 MB | **`-55.0%`** |
| 512     | 3,580,000.3    | 24,525,076.6 | **`6.85x`** | 103.57 MB | 23.32 MB | **`-77.5%`** |

### 3. Controlled Ablations (`500 steps`, `seed=1337`, `dev_eval.txt`)

| Ablation | Baseline | Variant | Val BPB Delta | Speedup / Step Time |
| :--- | :--- | :--- | ---: | ---: |
| **Normalization (CPU, FP32)** | LayerNorm (`2.3931` BPB) | RMSNorm (`2.3934` BPB, `-1,760` params) | `+0.0003` | **`1.06x`** (`1079` → `1017 ms/step`) |
| **Precision (Tesla T4)** | FP32 (`2.3888` BPB) | AMP FP16 (`2.3929` BPB) | `+0.0041` | **`1.63x`** (`26` → `16 ms/step`, `13s` → `8s`) |

---

## Quickstart

Run all commands from the `starter/` directory:

```bash
# Train (supports --norm layernorm|rmsnorm, --precision fp32|fp16|bf16, --device auto|cpu|cuda)
python train.py --data ../data/train_corpus.txt --steps 2000 --out ckpt.pt

# Evaluate dev BPB
python evaluate.py --checkpoint ckpt.pt --text_file ../data/dev_eval.txt

# Verify KV-cache numerical parity & decode speedup
python test_kv_cache.py

# Benchmark SDPA vs. Manual Attention
python bench_sdpa.py