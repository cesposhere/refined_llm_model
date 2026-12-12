import time
import tracemalloc
import torch
from model import Config, SelfAttention


@torch.no_grad()
def run_benchmark(seq_lens=(128, 256, 512), batch_size=16, iters=50):
    device = "cuda" if torch.cuda.is_available() else "cpu"
    dtype = torch.bfloat16 if device == "cuda" else torch.float32
    print(f"Device: {device} | Dtype: {dtype} | Batch: {batch_size}\n")
    print(f"{'SeqLen':>6} | {'Manual tok/s':>12} | {'SDPA tok/s':>10} | {'Speedup':>7} | {'Manual MB':>9} | {'SDPA MB':>7} | {'Mem Drop':>8}")
    print("-" * 76)

    for T in seq_lens:
        x = torch.randn(batch_size, T, 160, device=device, dtype=dtype)
        stats = {}
        for mode, use_sdpa in [("manual", False), ("sdpa", True)]:
            cfg = Config(use_sdpa=use_sdpa, dropout=0.0)
            layer = SelfAttention(cfg).to(device=device, dtype=dtype).eval()

            for _ in range(10):
                _ = layer(x)

            if device == "cuda":
                torch.cuda.synchronize()
                torch.cuda.reset_peak_memory_stats()
            else:
                tracemalloc.start()

            t0 = time.perf_counter()
            for _ in range(iters):
                _ = layer(x)
            if device == "cuda":
                torch.cuda.synchronize()
                peak_mb = torch.cuda.max_memory_allocated() / (1024 ** 2)
            else:
                _, peak = tracemalloc.get_traced_memory()
                tracemalloc.stop()
                peak_mb = peak / (1024 ** 2)

            elapsed = time.perf_counter() - t0
            stats[mode] = ((batch_size * T * iters) / elapsed, peak_mb)

        m_tps, m_mb = stats["manual"]
        s_tps, s_mb = stats["sdpa"]
        speedup = s_tps / m_tps
        mem_drop = (1.0 - s_mb / m_mb) * 100.0 if m_mb > 0 else 0.0
        print(f"{T:>6} | {m_tps:>12.1f} | {s_tps:>10.1f} | {speedup:>6.2f}x | {m_mb:>9.2f} | {s_mb:>7.2f} | {mem_drop:>+7.1f}%")


if __name__ == "__main__":
    run_benchmark()
