# From-Scratch GPT Language Model (2,000-Step Speedrun & Benchmarks)

A compact PyTorch GPT language model trained from scratch under a **2,000,000-parameter** and **2,000-step** cap, minimizing Bits-Per-Byte (`bpb`) on a mixed English/Hindi corpus, extended with KV-caching, SDPA benchmarking, and normalization/precision ablations.

## Architecture & Highlights
- **Model (`starter/model.py`):** 5-layer, 5-head pre-norm GPT (`n_embd=160`, `head_dim=32`, `d_ff=640`, `block_size=256`, `vocab_size=1024`, `dropout=0.05`, tied input/output embeddings) totaling **1,751,520 parameters**.
- **Tokenizer (`starter/tokenizer.py`):** Pure-Python lossless UTF-8 Byte-Pair Encoding (BPE) tokenizer (`vocab_size=1024`, `starter/bpe_merges.json`) with per-word caching.
- **KV-Cached Decoding (`GPT.generate`):** Incremental `past_kv` caching across attention layers with offset positional embeddings (`2.40x` CPU decode speedup verified by `starter/test_kv_cache.py`).
- **SDPA vs. Manual Attention (`starter/bench_sdpa.py`):** Configurable `use_sdpa` flag comparing `F.scaled_dot_product_attention` against manual `triu`-masked attention.
- **Ablation Controls (`starter/train.py`):** CLI flags for `--norm {layernorm,rmsnorm}`, `--precision {fp32,bf16,fp16}`, and `--device {auto,cpu,cuda}` with `torch.amp.autocast` and `GradScaler` support.

## Repository Structure
- `starter/model.py` — `Config`, `RMSNorm`, `SelfAttention`, `Block`, and `GPT` (`forward` + `generate`).
- `starter/train.py` — Training loop (AdamW with weight-decay groups, cosine LR schedule with warmup, gradient clipping, AMP/device flags).
- `starter/evaluate.py` — Sliding-window Bits-Per-Byte (`bpb`) evaluation script.
- `starter/tokenizer.py` & `starter/bpe_merges.json` — Custom BPE tokenizer and trained merge table.
- `starter/test_kv_cache.py` — Greedy token parity, logit drift check, and KV-cache decode speedup benchmark.
- `starter/bench_sdpa.py` — Attention throughput and memory benchmark across sequence lengths `(128, 256, 512)`.
- `starter/ckpt.pt` — 2,000-step trained checkpoint (`2.0931 bpb` on `data/dev_eval.txt`).
- `data/train_corpus.txt` & `data/dev_eval.txt` — Training and dev evaluation corpora.

## Environment Setup

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
pip install -r requirements.txt
```

*(Note: `requirements.txt` uses PyTorch's lightweight CPU-only wheel index. If you are running on a CUDA GPU, install standard CUDA-enabled PyTorch instead via `pip install torch`.)*

*(On Linux/macOS: `python3 -m venv .venv && source .venv/bin/activate && pip install -r requirements.txt`.)*

## Usage

Run commands from the `starter/` directory:

```powershell
# Evaluate checkpoint (dev BPB)
python evaluate.py --checkpoint ckpt.pt --text_file ../data/dev_eval.txt

# Verify KV-cache equivalence & measure decode speedup
python test_kv_cache.py

# Benchmark SDPA vs. manual causal attention
python bench_sdpa.py

# Train (2,000 steps)
python train.py --data ../data/train_corpus.txt --steps 2000 --out ckpt.pt

# Ablation example (RMSNorm vs. LayerNorm, or AMP on CUDA)
python train.py --data ../data/train_corpus.txt --steps 500 --seed 1337 --norm rmsnorm --precision fp32 --out ckpt_rms.pt
```
