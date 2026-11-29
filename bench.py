"""Benchmark the custom kernels against PyTorch eager / cuBLAS.

Times each op with CUDA events after a warmup, reports the median, prints a
markdown table and writes results/results_<gpu>.json.

    python bench.py               # default shapes
    python bench.py --iters 200
"""
import argparse
import json
import re
import statistics
from pathlib import Path

import torch
import torch.nn.functional as F

import fused_kernels as fk


def time_ms(fn, warmup, iters):
    for _ in range(warmup):
        fn()
    torch.cuda.synchronize()
    times = []
    for _ in range(iters):
        start, end = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
        start.record()
        fn()
        end.record()
        end.synchronize()
        times.append(start.elapsed_time(end))
    return statistics.median(times)


def cases():
    """Yield (op, shape label, dtype, ours, baseline name, baseline, bytes moved, flops)."""
    p = 0.1
    for dtype in (torch.float32, torch.float16):
        es = torch.finfo(dtype).bits // 8
        for rows, cols in ((4096, 4096), (16384, 4096)):
            x = torch.randn(rows, cols, device="cuda", dtype=dtype)
            b = torch.randn(cols, device="cuda", dtype=dtype)
            yield ("bias+gelu+dropout", f"{rows}x{cols}", dtype,
                   lambda x=x, b=b: fk.bias_gelu_dropout(x, b, p, 0),
                   "eager add+gelu+dropout",
                   lambda x=x, b=b: F.dropout(F.gelu(x + b, approximate="tanh"), p, training=True),
                   2 * x.numel() * es, None)
        for rows, cols in ((8192, 1024), (4096, 4096), (1024, 16384)):
            x = torch.randn(rows, cols, device="cuda", dtype=dtype)
            yield ("softmax", f"{rows}x{cols}", dtype,
                   lambda x=x: fk.softmax(x), "F.softmax",
                   lambda x=x: F.softmax(x, dim=-1), 2 * x.numel() * es, None)
        for n in (1024, 2048, 4096):
            a = torch.randn(n, n, device="cuda", dtype=dtype)
            bm = torch.randn(n, n, device="cuda", dtype=dtype)
            yield ("gemm", f"{n}x{n}x{n}", dtype,
                   lambda a=a, bm=bm: fk.gemm(a, bm), "torch.matmul (cuBLAS)",
                   lambda a=a, bm=bm: torch.matmul(a, bm), None, 2 * n ** 3)


def throughput(ms, nbytes, flops):
    if flops:
        return f"{flops / ms / 1e9:.2f} TFLOP/s"
    return f"{nbytes / ms / 1e6:.1f} GB/s"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--warmup", type=int, default=20)
    ap.add_argument("--iters", type=int, default=100)
    args = ap.parse_args()

    assert torch.cuda.is_available(), "bench.py needs a CUDA GPU"
    torch.backends.cuda.matmul.allow_tf32 = False  # compare fp32 GEMM against true fp32 cuBLAS
    gpu = torch.cuda.get_device_name()

    rows = []
    for op, shape, dtype, ours, base_name, base, nbytes, flops in cases():
        t_ours = time_ms(ours, args.warmup, args.iters)
        t_base = time_ms(base, args.warmup, args.iters)
        rows.append(dict(op=op, shape=shape, dtype=str(dtype).replace("torch.", ""), baseline=base_name,
                         ours_ms=round(t_ours, 4), baseline_ms=round(t_base, 4),
                         ours_throughput=throughput(t_ours, nbytes, flops),
                         baseline_throughput=throughput(t_base, nbytes, flops),
                         speedup=round(t_base / t_ours, 3)))
        torch.cuda.empty_cache()

    lines = [f"GPU: {gpu}, torch {torch.__version__}, CUDA {torch.version.cuda}", "",
             "| op | shape | dtype | ours (ms) | baseline | baseline (ms) | ours | baseline | speedup |",
             "|---|---|---|---|---|---|---|---|---|"]
    for r in rows:
        lines.append(f"| {r['op']} | {r['shape']} | {r['dtype']} | {r['ours_ms']:.4f} | {r['baseline']} | "
                     f"{r['baseline_ms']:.4f} | {r['ours_throughput']} | {r['baseline_throughput']} | "
                     f"{r['speedup']:.2f}x |")
    print("\n".join(lines))

    out = Path(__file__).resolve().parent / "results" / f"results_{re.sub(r'[^A-Za-z0-9]+', '_', gpu).strip('_')}.json"
    out.parent.mkdir(exist_ok=True)
    out.write_text(json.dumps(dict(gpu=gpu, torch=torch.__version__, cuda=torch.version.cuda,
                                   warmup=args.warmup, iters=args.iters, results=rows), indent=2))
    print(f"\nwrote {out}")


if __name__ == "__main__":
    main()
