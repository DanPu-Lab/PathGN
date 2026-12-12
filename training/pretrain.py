"""Train one shared VICReg encoder for one seed on the SSL partition."""
import numpy as np
import torch

from models.pathgn import SSLModel
from pathgn_io import dump_json, read_json, unique_dir
from .objectives import augment_pair, vicreg_loss
from .randomness import _seed, epoch_batches
from .runtime import Dataset, cpu_state, device_for


def pretrain(data, cfg, seed, device, dest):
    dest = unique_dir(dest)
    _seed(seed, device, cfg)
    order = np.random.default_rng(seed + 1000)
    aug = torch.Generator(device=device).manual_seed(seed + 3000)
    model = SSLModel(cfg["dropout"]).to(device)
    opt = torch.optim.AdamW(model.parameters(), lr=cfg["ssl_lr"], weight_decay=cfg["ssl_weight_decay"],
                            betas=tuple(cfg["adam_betas"]), eps=cfg["adam_eps"])
    if cfg["schedule"] != "constant" or cfg["epochs"] < 1 or cfg["min_batch_size"] < 2:
        raise ValueError("SSL requires a constant schedule, positive epochs and at least two members per batch.")
    rows = data.indices("ssl")
    history = []
    for epoch in range(1, cfg["epochs"] + 1):
        model.train()
        total = 0.
        for ix in epoch_batches(order.permutation(rows), cfg["ssl_batch_size"], cfg["min_batch_size"]):
            g, n = data.batch(ix, device, "both")
            view1 = augment_pair(g, n, generator=aug, **cfg["augmentation"])
            view2 = augment_pair(g, n, generator=aug, **cfg["augmentation"])
            loss, _ = vicreg_loss(model(*view1), model(*view2), cfg["vicreg_coefficients"],
                                  cfg["vicreg_variance_epsilon"], cfg["vicreg_std_target"])
            if not torch.isfinite(loss):
                raise FloatingPointError("Nonfinite SSL loss")
            opt.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), cfg["grad_clip"], error_if_nonfinite=True)
            opt.step()
            total += loss.detach().item() * len(ix)
        history.append({"epoch": epoch, "loss": total / len(rows)})
        print(f"SSL seed {seed}, epoch {epoch}, loss {total / len(rows):.5f}", flush=True)
    torch.save(cpu_state(model), dest / "ssl.pt")
    dump_json(dest / "stage.json", {"stage": "ssl", "seed": seed, "epochs": cfg["epochs"],
                                    "dataset": data.identity, "history": history, "config": cfg})


def run(args):
    pretrain(Dataset(args.data), read_json(args.config)["ssl"], args.seed, device_for(args.device), args.out)
