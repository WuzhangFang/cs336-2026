import timeit
import torch
import os
import argparse
import torch.distributed as dist
import torch.multiprocessing as mp
import numpy as np
from dataclasses import dataclass
from cs336_basics.model import BasicsTransformerLM
from cs336_basics.nn_utils import cross_entropy
from cs336_basics.optimizer import AdamW
from cs336_systems.ddp import NaiveDDP


DEFAULT_DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")


@dataclass
class BenchmarkConfig:
    d_model: int = 768
    d_ff: int = 3072
    num_layers: int = 12
    num_heads: int = 12
    vocab_size: int = 10_000
    context_length: int = 512
    batch_size: int = 4
    warmup_steps: int = 5
    measure_steps: int = 10
    device: torch.device = DEFAULT_DEVICE
    mixed_precision: bool = False


def parse_args() -> BenchmarkConfig:
    """
    Store the parameters in a dataclass
    """
    parser = argparse.ArgumentParser(description="Naive Benchmarking DDP")
    parser.add_argument("--d_model", type=int, default=768)
    parser.add_argument("--d_ff", type=int, default=3072)
    parser.add_argument("--num_layers", type=int, default=12)
    parser.add_argument("--num_heads", type=int, default=12)
    parser.add_argument("--vocab_size", type=int, default=10_000)
    parser.add_argument("--context_length", type=int, default=512)
    parser.add_argument("--batch_size", type=int, default=4)
    parser.add_argument("--warmup_steps", type=int, default=5)
    parser.add_argument("--measure_steps", type=int, default=10)
    parser.add_argument("--device", type=torch.device, default=DEFAULT_DEVICE)
    parser.add_argument("--mixed_precision", action="store_true")

    return BenchmarkConfig(**vars(parser.parse_args()))


def initialize_model(cfg: BenchmarkConfig) -> BasicsTransformerLM:
    """
    initialize a model based on the dataclass cfg
    """
    model = BasicsTransformerLM(cfg.vocab_size, cfg.context_length, cfg.d_model, cfg.num_layers, cfg.num_heads, cfg.d_ff)
    return model.to(cfg.device)


def generate_random_data(cfg, world_size):
    """
    generate a random batch of tokens and targets based on the dataclass cfg
    """
    shape = (cfg.batch_size // world_size, cfg.context_length)
    tokens = torch.randint(0, cfg.vocab_size, shape, device=cfg.device)
    targets = torch.randint(0, cfg.vocab_size, shape, device=cfg.device)
    return (tokens, targets)


def sync(cfg: BenchmarkConfig):
    # .type is "cuda" for both "cuda" and "cuda:0", so the check works for any index
    if cfg.device.type == "cuda":
        torch.cuda.synchronize(cfg.device)


def check_gpus(cfg: BenchmarkConfig, world_size):
    """
    exit early if there are fewer GPUs than ranks (nccl needs one GPU per rank)
    """
    if cfg.device.type == "cuda" and torch.cuda.device_count() < world_size:
        raise SystemExit(
            f"Need {world_size} GPUs (one per rank) but found {torch.cuda.device_count()}. "
            "Use --device cpu to run with gloo instead."
        )


def setup(rank, world_size, backend):
    os.environ["MASTER_ADDR"] = "localhost"
    os.environ["MASTER_PORT"] = "29500"
    dist.init_process_group(backend, rank=rank, world_size=world_size)


def worker(rank, world_size, cfg):
    if cfg.device.type == "cuda":
        backend = "nccl"
        cfg.device = torch.device(f"cuda:{rank}")  # one GPU per rank
        torch.cuda.set_device(cfg.device)
    else:
        backend = "gloo"
    setup(rank, world_size, backend)

    torch.manual_seed(rank)  # different data per rank; NaiveDDP syncs the weights
    model = NaiveDDP(initialize_model(cfg))
    times, comm_times = run_benchmark(cfg, model, world_size)

    if rank == 0:
        print(f"backend: {backend}, world_size: {world_size}")
        print(f"step: {np.mean(times):.4f} ± {np.std(times):.4f} s")
        print(f"comm: {np.mean(comm_times):.4f} ± {np.std(comm_times):.4f} s")
        print(f"comm fraction: {np.sum(comm_times) / np.sum(times):.1%}")
    dist.destroy_process_group()


def run_step(cfg, model, tokens, targets, optimizer=None):
    ctx = torch.autocast(device_type=cfg.device.type, dtype=torch.bfloat16, enabled=cfg.mixed_precision)
    optimizer.zero_grad()  # clear old gradients
    with ctx:
        logits = model(tokens)  # forward
        loss = cross_entropy(logits, targets)
    loss.backward()  # each rank gets its LOCAL gradients
    sync(cfg)  # timing only: wait for backward to finish
    start = timeit.default_timer()  # timing only
    # gradients are averaged across ranks here (one all-reduce per parameter)
    model.finish_gradient_synchronization()
    sync(cfg)  # timing only
    comm_time = timeit.default_timer() - start  # timing only
    optimizer.step()  # update using the AVERAGED gradients
    return comm_time


def run_benchmark(cfg, model, world_size):
    """
    run the benchmark based on the dataclass cfg
    """
    optimizer = AdamW(model.parameters(), lr=1e-3)
    tokens, targets = generate_random_data(cfg, world_size)
    # warmup steps
    for _ in range(cfg.warmup_steps):
        run_step(cfg, model, tokens, targets, optimizer)
    sync(cfg)

    # start the timer
    times = []
    comm_times = []
    for _ in range(cfg.measure_steps):
        start = timeit.default_timer()
        comm = run_step(cfg, model, tokens, targets, optimizer)
        sync(cfg)
        elapsed = timeit.default_timer() - start
        times.append(elapsed)
        comm_times.append(comm)

    return times, comm_times


if __name__ == "__main__":
    cfg = parse_args()
    world_size = 2
    check_gpus(cfg, world_size)
    mp.spawn(worker, args=(world_size, cfg), nprocs=world_size, join=True)
