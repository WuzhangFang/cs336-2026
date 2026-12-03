"""Benchmark naive PyTorch scaled dot-product attention (no multi-head).

For each (d_model, seq_len) pair we report:
  - average forward-pass time
  - average backward-pass time (backward only, forward excluded)
  - GPU memory in use right before backward (i.e. with the activations
    saved for backward still alive, dominated by the seq_len^2 score matrices)
Configurations that run out of GPU memory are reported as OOM.
"""

import timeit

import torch

from cs336_basics.model import scaled_dot_product_attention

scaled_dot_product_attention = torch.compile(scaled_dot_product_attention)

batch_size = 8

device = torch.device("cuda")

n_warmup = 2
n_step = 4

for d_model in [16, 32, 64, 128]:
    for seq_len in [256, 1024, 4096, 8192, 16384]:
        Q = K = V = out = None
        try:
            shape = (batch_size, seq_len, d_model)
            Q = torch.rand(shape, device=device, requires_grad=True)
            K = torch.rand(shape, device=device, requires_grad=True)
            V = torch.rand(shape, device=device, requires_grad=True)

            # Warmup: run both forward and backward so CUDA kernels are
            # compiled/cached and the allocator is warmed up before timing.
            for _ in range(n_warmup):
                scaled_dot_product_attention(Q, K, V).sum().backward()
                Q.grad = K.grad = V.grad = None
            torch.cuda.synchronize(device)

            # Forward: time n_step forward passes. Sync after each step because
            # CUDA kernels launch asynchronously; without it we'd only time
            # the kernel launches, not the actual GPU work.
            start = timeit.default_timer()
            for _ in range(n_step):
                scaled_dot_product_attention(Q, K, V)
                torch.cuda.synchronize(device)
            t_forward = timeit.default_timer() - start

            # Backward: each step needs a fresh forward pass (to build the
            # autograd graph), but only .backward() itself is timed.
            t_backward = 0.0
            for _ in range(n_step):
                out = scaled_dot_product_attention(Q, K, V)
                torch.cuda.synchronize(device)  # ensure forward is done before timing

                # Memory right before backward: `out` keeps the graph alive, so
                # this includes the attention scores/probs saved for backward.
                mem = torch.cuda.memory_allocated(device) / 1024**2  # MiB

                start = timeit.default_timer()
                # .backward() needs a scalar; .sum() gives an upstream grad of 1s.
                out.sum().backward()
                torch.cuda.synchronize(device)
                t_backward += timeit.default_timer() - start

                # Drop grads so they don't accumulate across steps.
                Q.grad = K.grad = V.grad = None

            print(
                f"d_model={d_model:4d} seq_len={seq_len:6d} | "
                f"fwd={t_forward / n_step * 1e3:9.3f} ms | "
                f"bwd={t_backward / n_step * 1e3:9.3f} ms | "
                f"mem_before_bwd={mem:10.1f} MiB"
            )
        except torch.cuda.OutOfMemoryError:
            print(f"d_model={d_model:4d} seq_len={seq_len:6d} | OOM")
        finally:
            # Free this config's tensors before the next one so earlier
            # allocations don't cause spurious OOMs on larger sizes.
            Q = K = V = out = None
            torch.cuda.empty_cache()
