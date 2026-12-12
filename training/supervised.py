"""Train the global predictor and region-specific experts with validation AP selection."""
from __future__ import annotations

import math
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
import torch
from sklearn.metrics import average_precision_score
from torch.nn import functional as F

from models.pathgn import SupervisedFusionModel, set_towers_trainable, transfer_backbone
from pathgn_io import ROUTES, dump_json, read_json, unique_dir
from .objectives import _parameter_groups, lr_factor
from .randomness import _seed, epoch_batches
from .runtime import Dataset, cpu_state, device_for, logits


def expert_groups(model, cfg):
    groups = []
    for head in (False, True):
        for no_decay in (False, True):
            params = [p for k, p in model.named_parameters() if k.startswith("head.") == head
                      and (p.ndim <= 1 or k.endswith(".bias")) == no_decay]
            if params:
                lr = cfg["backbone_lr"] * (cfg["head_multiplier"] if head else 1.)
                groups.append(dict(params=params, lr=lr, base_lr=lr,
                                   weight_decay=0. if no_decay else cfg["weight_decay"]))
    return groups


def fit_model(data, cfg, region, init, mode, seed, device, dest):
    expert = region != "global"
    train = data.indices("train", region if expert else None)
    val = data.indices("validation", region if expert else None)
    for name, ix in [("training", train), ("validation", val)]:
        if set(np.unique(data.labels[ix])) != {0., 1.}:
            raise ValueError(f"{region} needs both classes in {name}. Supply more independent annotated blocks or fixed assignments.")
    if cfg["max_epochs"] < 1 or cfg["batch_size"] < 1:
        raise ValueError("Batch size and epoch limit must be positive.")
    if not expert and (cfg["schedule"] != "constant" or not 0 < cfg["eval_fraction"] <= 1):
        raise ValueError("Global fitting requires a constant schedule and eval_fraction in (0, 1].")
    _seed(seed, device, cfg)
    order = np.random.default_rng(seed + 1000)
    model = SupervisedFusionModel(cfg["dropout"]).to(device)
    if init is not None:
        transfer_backbone(model, init)
    lrs = cfg.get("global_lrs", [cfg.get("backbone_lr")])
    groups = expert_groups(model, cfg) if expert else _parameter_groups(model, lrs)
    opt = torch.optim.AdamW(groups, lr=lrs[0], weight_decay=cfg["weight_decay"],
                            betas=tuple(cfg["adam_betas"]), eps=cfg["adam_eps"])
    positives = data.labels[train].sum()
    pw = torch.tensor(float((len(train) - positives) / positives) ** cfg["pos_weight_power"],
                      device=device, dtype=torch.float32)
    bpe = math.ceil(len(train) / cfg["batch_size"])
    batch = lambda ix: data.batch(ix, device, mode)
    step, stale, best_ap, best_epoch, best = 0, 0, -np.inf, 0., None
    history = []
    stop = False
    for epoch in range(1, cfg["max_epochs"] + 1):
        model.train()
        if expert:
            set_towers_trainable(model, epoch > cfg["freeze_tower_epochs"])
        batches = epoch_batches(order.permutation(train), cfg["batch_size"])
        f = 1. if expert else cfg["eval_fraction"]
        eval_at = {min(bpe, math.ceil(bpe * min(1., i * f))) for i in range(1, math.ceil(1 / f) + 1)}
        seen, total = 0, 0.
        for j, ix in enumerate(batches, 1):
            step += 1
            if expert:
                factor = lr_factor(step, cfg["max_epochs"] * bpe, cfg["warmup_epochs"] * bpe, cfg["min_lr_ratio"])
                for group in opt.param_groups:
                    group["lr"] = group["base_lr"] * factor
            y = torch.as_tensor(data.labels[ix], device=device)
            loss = F.binary_cross_entropy_with_logits(model(*batch(ix)), y, pos_weight=pw)
            if not torch.isfinite(loss):
                raise FloatingPointError(f"Nonfinite loss in {region}")
            opt.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), cfg["grad_clip"], error_if_nonfinite=True)
            opt.step()
            seen += len(ix)
            total += loss.detach().item() * len(ix)
            if j in eval_at:
                z = logits(model, batch, val, cfg["inference_batch_size"])
                position = epoch - 1 + j / bpe
                ap = float(average_precision_score(data.labels[val], z))
                if ap > best_ap + cfg["selection_min_delta"]:
                    best_ap, best_epoch, best, stale = ap, position, cpu_state(model), 0
                else:
                    stale += 1
                history.append({"epoch": position, "validation_ap": ap, "loss": total / seen,
                                "towers_trainable": not expert or epoch > cfg["freeze_tower_epochs"]})
                model.train()
                if position >= cfg["min_epochs"] and (
                    (expert and stale >= cfg["patience"]) or (not expert and position - best_epoch >= cfg["patience"])
                ):
                    stop = True
                    break
        if stop:
            break
    if best is None:
        raise RuntimeError("No validation checkpoint was selected.")
    torch.save(best, dest / (region + ".pt"))
    print(f"{region}: selected epoch {best_epoch:g}, validation AP {best_ap:.5f}", flush=True)
    return {"dropout": float(cfg["dropout"]), "selected_epoch": best_epoch, "validation_ap": best_ap,
            "init": "ssl" if init is not None else "random", "history": history}


def select_expert(data, cfg, region, seed, device, dest, baseline):
    alternative = dict(cfg, backbone_lr=1e-5, head_multiplier=30., dropout=.1)
    with TemporaryDirectory(dir=dest) as tmp:
        candidate = fit_model(data, alternative, region, None, "both", seed, device, Path(tmp))
        use_alt = candidate["validation_ap"] > baseline["validation_ap"] + 1e-4
        if use_alt:
            (Path(tmp) / (region + ".pt")).replace(dest / (region + ".pt"))
    record = candidate if use_alt else baseline
    record["profile_selection"] = {"seed": seed, "selected": "B" if use_alt else "A",
                                   "validation_ap_A": baseline["validation_ap"],
                                   "validation_ap_B": candidate["validation_ap"]}
    return record, alternative if use_alt else cfg


def supervised(data, config, seed, device, dest, *, ssl=None, system="pathgn"):
    from evaluation.ablations import design

    spec = design(system)
    state = None
    if spec["ssl_global"] or spec["ssl_experts"]:
        if ssl is None:
            raise ValueError("This system requires --ssl from the same dataset and seed.")
        meta = read_json(Path(ssl) / "stage.json")
        if (meta["stage"], meta["dataset"], meta["seed"], meta["epochs"]) != (
                "ssl", data.identity, seed, config["ssl"]["epochs"]):
            raise ValueError("SSL seed, data, or epoch count differs from the requested training run.")
        state = torch.load(Path(ssl) / "ssl.pt", weights_only=True, map_location="cpu")
    dest = unique_dir(dest)
    records = {}
    effective = {**config, "experts": dict(config["experts"])}
    for region in ["global", *(ROUTES if spec["experts"] else ())]:
        expert = region != "global"
        cfg = dict(config["experts"][region] if expert else config["global"])
        if expert and spec["freeze"] is not None:
            cfg["freeze_tower_epochs"] = spec["freeze"]
        use_ssl = spec["ssl_experts"] if expert else spec["ssl_global"]
        records[region] = fit_model(data, cfg, region, state if use_ssl else None,
                                    spec["input"], seed, device, dest)
        if expert:
            if system == "random-sup" and seed == 101:
                records[region], cfg = select_expert(data, cfg, region, seed, device, dest, records[region])
            effective["experts"][region] = cfg
    dump_json(dest / "stage.json", {"stage": "supervised", "system": system, "seed": seed,
              "dataset": data.identity, "input": spec["input"], "models": records,
              "training_config": effective})
    return effective


def run(args):
    supervised(Dataset(args.data), read_json(args.config), args.seed, device_for(args.device),
               args.out, ssl=args.ssl, system=args.system)
