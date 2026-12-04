"""Benchmark the retained BF16 NT call with prepacked weights and a reused output."""
import argparse
import json
from statistics import median

import torch

from prepared_bf16 import PreparedBF16NT


@torch.inference_mode()
def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--device", type=int, default=0)
    parser.add_argument("--samples", type=int, default=61)
    args = parser.parse_args()
    if args.samples < 1:
        parser.error("--samples must be positive")

    torch.cuda.set_device(args.device)
    device = torch.device("cuda", args.device)
    torch.set_float32_matmul_precision("highest")
    m, n, k = 4096, 7168, 16384
    rng = torch.Generator(device=device).manual_seed(936)
    x = torch.empty((m, k), device=device, dtype=torch.bfloat16)
    weight = torch.empty((n, k), device=device, dtype=torch.bfloat16)
    out = torch.empty((m, n), device=device, dtype=torch.bfloat16)
    x.random_(-8, 9, generator=rng)
    weight.random_(-8, 9, generator=rng)
    op = PreparedBF16NT(weight)
    out.fill_(float("nan"))
    op(x, out)

    # All partial sums for these integer operands fit in the exact FP32 range.
    weight_fp32 = weight.float()
    for start in range(0, m, 512):
        rows = slice(start, start + 512)
        expected = (x[rows].float() @ weight_fp32.T).bfloat16()
        if not torch.equal(out[rows].view(torch.int16), expected.view(torch.int16)):
            raise RuntimeError(f"BF16 bitwise check failed at output rows {rows}")
    del weight_fp32, expected

    for _ in range(5):
        op(x, out)
    torch.cuda.synchronize()
    start = torch.cuda.Event(enable_timing=True)
    end = torch.cuda.Event(enable_timing=True)
    samples = []
    for _ in range(args.samples):
        out.zero_()
        start.record()
        op(x, out)
        end.record()
        end.synchronize()
        samples.append(start.elapsed_time(end))

    latency = median(samples)
    tflops = 2 * m * n * k / (latency * 1e9)
    info = torch.cuda.get_device_properties(device)
    print(json.dumps({
        "device": info.name,
        "arch": info.gcnArchName,
        "shape_mnk": [m, n, k],
        "torch": torch.__version__,
        "hip": torch.version.hip,
        "full_integer_output_bitwise_equal": True,
        "median_ms": latency,
        "effective_tflops": tflops,
        "percent_of_491_52_tflops": 100 * tflops / 491.52,
        "samples_ms": samples,
    }, indent=2))


if __name__ == "__main__":
    main()
