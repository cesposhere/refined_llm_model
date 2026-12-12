import time
import torch
from model import Config, GPT


def load_model(ckpt_path="ckpt.pt", device="cpu"):
    ckpt = torch.load(ckpt_path, map_location=device, weights_only=False)
    cfg_dict = ckpt.get("config", {})
    cfg = Config(**{k: v for k, v in cfg_dict.items() if k in Config.__dataclass_fields__})
    model = GPT(cfg).to(device)
    model.load_state_dict(ckpt["model"])
    model.eval()
    return model


@torch.no_grad()
def verify_and_benchmark(ckpt_path="ckpt.pt", prompt_len=64, gen_tokens=128, tol=2e-5):
    device = "cuda" if torch.cuda.is_available() else "cpu"
    model = load_model(ckpt_path, device=device)
    torch.manual_seed(42)
    prompt = torch.randint(0, model.cfg.vocab_size, (1, prompt_len), device=device)

    # 1. Non-cached baseline
    ids_full = prompt.clone()
    logits_full = []
    t0 = time.perf_counter()
    for _ in range(gen_tokens):
        logits, _ = model(ids_full, use_cache=False)
        next_logits = logits[:, -1, :]
        logits_full.append(next_logits)
        ids_full = torch.cat([ids_full, next_logits.argmax(dim=-1, keepdim=True)], dim=-1)
    if device == "cuda":
        torch.cuda.synchronize()
    t_full = time.perf_counter() - t0

    # 2. Cached decode
    ids_cached = prompt.clone()
    logits_cached = []
    t0 = time.perf_counter()
    logits, _, past_kvs = model(ids_cached, use_cache=True)
    next_logits = logits[:, -1, :]
    logits_cached.append(next_logits)
    next_tok = next_logits.argmax(dim=-1, keepdim=True)
    ids_cached = torch.cat([ids_cached, next_tok], dim=-1)
    for _ in range(gen_tokens - 1):
        logits, _, past_kvs = model(next_tok, past_kvs=past_kvs, use_cache=True)
        next_logits = logits[:, -1, :]
        logits_cached.append(next_logits)
        next_tok = next_logits.argmax(dim=-1, keepdim=True)
        ids_cached = torch.cat([ids_cached, next_tok], dim=-1)
    if device == "cuda":
        torch.cuda.synchronize()
    t_cached = time.perf_counter() - t0

    max_drift = (torch.stack(logits_full) - torch.stack(logits_cached)).abs().max().item()
    assert torch.equal(ids_full, ids_cached), "FAIL: Greedy tokens diverged!"
    assert max_drift < tol, f"FAIL: Max logit drift {max_drift:.2e} >= {tol:.2e}"

    # 3. Verify GPT.generate() matches as well
    ids_gen_cached = model.generate(prompt.clone(), max_new_tokens=gen_tokens, use_cache=True)
    ids_gen_full = model.generate(prompt.clone(), max_new_tokens=gen_tokens, use_cache=False)
    assert torch.equal(ids_gen_cached, ids_cached), "FAIL: generate(use_cache=True) diverged!"
    assert torch.equal(ids_gen_full, ids_full), "FAIL: generate(use_cache=False) diverged!"

    print(f"PASS | Device: {device} | Tokens identical | Max logit drift: {max_drift:.2e}")
    print(f"Non-cached: {gen_tokens / t_full:.1f} tok/s | Cached: {gen_tokens / t_cached:.1f} tok/s | Speedup: {t_full / t_cached:.2f}x")


if __name__ == "__main__":
    verify_and_benchmark()
