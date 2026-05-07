"""
Model profiler: compute FLOPs, parameter count, latency, and memory usage.

Used to evaluate edge-deployment suitability.
"""

import time

import torch
import torch.nn as nn


def profile_model(
    model: nn.Module,
    input_size: tuple = (1, 3, 224, 224),
    device: str = "cuda",
    num_warmup: int = 10,
    num_runs: int = 100,
) -> dict:
    """
    Profile a model for edge-deployment metrics.

    Returns:
        dict with params, flops, latency_ms, memory_mb, model_size_mb
    """
    model = model.to(device)
    model.eval()

    # --- Parameter count ---
    total_params = sum(p.numel() for p in model.parameters())
    trainable_params = sum(p.numel() for p in model.parameters() if p.requires_grad)

    # --- Model size (MB) ---
    model_size_mb = total_params * 4 / (1024 ** 2)  # float32

    # --- FLOPs ---
    flops = _estimate_flops(model, input_size, device)

    # --- Inference latency ---
    dummy = torch.randn(*input_size, device=device)
    latency_ms = _measure_latency(model, dummy, num_warmup, num_runs, device)

    # --- GPU memory ---
    memory_mb = _measure_memory(model, dummy, device)

    results = {
        "total_params": total_params,
        "trainable_params": trainable_params,
        "model_size_mb": model_size_mb,
        "flops": flops,
        "gflops": flops / 1e9 if flops else None,
        "latency_ms": latency_ms,
        "fps": 1000.0 / latency_ms if latency_ms > 0 else 0,
        "gpu_memory_mb": memory_mb,
    }

    # Print summary
    print("\n" + "=" * 50)
    print("  MODEL PROFILE")
    print("=" * 50)
    print(f"  Parameters:     {total_params:>12,}")
    print(f"  Size (MB):      {model_size_mb:>12.2f}")
    if flops:
        print(f"  GFLOPs:         {flops / 1e9:>12.3f}")
    print(f"  Latency (ms):   {latency_ms:>12.2f}")
    print(f"  Throughput:     {1000.0 / max(latency_ms, 1e-6):>12.1f} img/s")
    if memory_mb:
        print(f"  GPU Memory (MB):{memory_mb:>12.1f}")
    print("=" * 50 + "\n")

    return results


def _estimate_flops(model: nn.Module, input_size: tuple, device: str) -> int | None:
    """Estimate FLOPs using thop if available."""
    try:
        from thop import profile as thop_profile
        dummy = torch.randn(*input_size, device=device)
        flops, _ = thop_profile(model, inputs=(dummy,), verbose=False)
        return int(flops)
    except ImportError:
        print("  [WARN] Install 'thop' for FLOPs computation: pip install thop")
        return None
    except Exception as e:
        print(f"  [WARN] FLOPs estimation failed: {e}")
        return None


@torch.no_grad()
def _measure_latency(
    model: nn.Module,
    dummy: torch.Tensor,
    num_warmup: int,
    num_runs: int,
    device: str,
) -> float:
    """Measure average inference latency in milliseconds."""
    # Warmup
    for _ in range(num_warmup):
        _ = model(dummy)

    if device == "cuda":
        torch.cuda.synchronize()

    start = time.perf_counter()
    for _ in range(num_runs):
        _ = model(dummy)
    if device == "cuda":
        torch.cuda.synchronize()
    elapsed = time.perf_counter() - start

    return (elapsed / num_runs) * 1000


@torch.no_grad()
def _measure_memory(
    model: nn.Module, dummy: torch.Tensor, device: str
) -> float | None:
    """Measure peak GPU memory during inference."""
    if device != "cuda" or not torch.cuda.is_available():
        return None

    torch.cuda.reset_peak_memory_stats()
    _ = model(dummy)
    torch.cuda.synchronize()
    peak = torch.cuda.max_memory_allocated() / (1024 ** 2)
    return peak
