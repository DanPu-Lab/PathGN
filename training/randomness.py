"""Seed independent streams for batch ordering and representation augmentation."""
import os
import random
import numpy as np
import torch


def _seed(seed: int, device: torch.device, config: dict) -> None:
    os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")
    random.seed(seed)
    torch.manual_seed(seed)
    if device.type == "cuda":
        torch.cuda.manual_seed_all(seed)
    torch.set_num_threads(config["num_threads"])
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    torch.backends.cudnn.benchmark = False
    torch.backends.cudnn.deterministic = config["deterministic"]
    torch.use_deterministic_algorithms(config["deterministic"])


def epoch_batches(order, batch_size, min_batch_size=1):
    if batch_size < min_batch_size or min_batch_size < 1:
        raise ValueError("Require batch_size >= min_batch_size >= 1.")
    if len(order) < min_batch_size:
        raise ValueError(f"Need at least {min_batch_size} training members")
    batches = [order[start:start + batch_size] for start in range(0, len(order), batch_size)]
    if len(batches) > 1 and len(batches[-1]) < min_batch_size:
        batches[-2] = np.concatenate((batches[-2], batches[-1]))
        batches.pop()
    return batches
