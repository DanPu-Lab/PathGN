"""Fit calibration and select the operating threshold on validation variants."""
import numpy as np
from scipy.optimize import minimize
from scipy.special import expit


def _affine_fit(logits, labels, config):
    z, y = np.asarray(logits, np.float64), np.asarray(labels, np.float64)
    if len(z) != len(y) or set(np.unique(y)) != {0, 1} or not np.isfinite(z).all():
        raise ValueError("Affine calibration requires finite paired logits and both classes")
    ra, rb = config["slope_regularization"], config["intercept_regularization"]

    def objective(ab):
        a, b = ab
        t = a * z + b
        error = expit(t) - y
        loss = np.mean(np.logaddexp(0.0, t) - y * t) + ra * (a - 1.0) ** 2 + rb * b ** 2
        gradient = np.array([np.mean(error * z) + 2 * ra * (a - 1.0),
                             np.mean(error) + 2 * rb * b], dtype=np.float64)
        return float(loss), gradient

    fit = minimize(objective, np.array([1.0, 0.0], dtype=np.float64), jac=True,
                   method="L-BFGS-B", bounds=[config["slope_bounds"], config["intercept_bounds"]],
                   options={name: config[name] for name in ("maxiter", "ftol", "gtol")})
    if not fit.success or not np.isfinite(fit.x).all() or not np.isfinite(fit.fun):
        raise RuntimeError("Affine calibration optimizer failed: " + str(fit.message))
    a, b = [float(x) for x in fit.x]
    if not config["slope_bounds"][0] <= a <= config["slope_bounds"][1] or a <= 0:
        raise RuntimeError("Affine calibration returned an invalid slope")
    if not config["intercept_bounds"][0] <= b <= config["intercept_bounds"][1]:
        raise RuntimeError("Affine calibration returned an invalid intercept")
    return {"status": "fitted", "slope": a, "intercept": b,
            "n": int(len(y)), "positive": int(y.sum()), "negative": int(len(y) - y.sum()),
            "objective": float(fit.fun), "iterations": int(fit.nit),
            "optimizer_success": True, "optimizer_message": str(fit.message)}


def operating_threshold(y, p, target=0.01):
    y, p = np.asarray(y), np.asarray(p, np.float64)
    if set(np.unique(y)) != {0, 1} or len(y) != len(p) or not np.isfinite(p).all() or not 0 <= target < 1:
        raise ValueError("Threshold fitting needs paired finite probabilities, both classes and a valid FPR.")
    negatives = np.sort(p[y == 0])
    candidates = np.r_[np.unique(p), np.nextafter(p.max(), np.inf)]
    fp = len(negatives) - np.searchsorted(negatives, candidates, side="left")
    return float(candidates[np.flatnonzero(fp / len(negatives) <= target)[0]])


def fit_recipe(g, experts, membership, y, cfg, regional=True, tune_weights=False, random_control=False):
    from sklearn.metrics import average_precision_score
    from models.routing import mixed_logit, probabilities
    from pathgn_io import ROUTES

    def fit(z, yy):
        result = _affine_fit(z, yy, cfg)
        return {k: result[k] for k in ("slope", "intercept")}

    if cfg["fit_split"] != "validation":
        raise ValueError("Calibration and threshold selection require the validation set.")
    weights = {r: float(cfg["routing_weights"][r]) for r in ROUTES}
    if not all(0 <= w <= 1 for w in weights.values()):
        raise ValueError("Expert fusion weights must lie in [0, 1].")
    recipe = {"global": fit(g, y), "regions": {}, "weights": weights}
    for r in ROUTES if regional else ():
        mask = membership[r]
        if set(np.unique(y[mask])) != {0, 1}:
            raise ValueError(f"{r} calibration needs both classes in its validation subset.")
        if (tune_weights or random_control) and experts is not None:
            prior = weights[r]
            grid = sorted({i / 10 for i in range(11)} | {prior}) if random_control else [i / 20 for i in range(21)]

            def criterion(w):
                ap = average_precision_score(y[mask], mixed_logit(g, experts, r, w, mask))
                return ap, -abs(w - prior)

            weights[r] = max(grid, key=criterion)
        z = mixed_logit(g, experts, r, weights[r], mask)
        recipe["regions"][r] = fit(z, y[mask])
    p = probabilities(g, experts, membership, recipe)
    return recipe, operating_threshold(y, p, cfg["target_fpr"])


def calibrate(data, trained, cfg, device, dest, tune_weights=False):
    from pathlib import Path
    from evaluation.ablations import design
    from inference.predict import predict_logits
    from models.bundle import load_models, save_bundle
    from pathgn_io import ROUTES, read_json

    trained = Path(trained)
    meta = read_json(trained / "stage.json")
    if meta["dataset"] != data.identity or meta["stage"] != "supervised":
        raise ValueError("Weights and validation dataset must come from the same preparation.")
    ix = data.indices("validation")
    membership = {r: data.routes[r][ix] for r in ROUTES}
    entries = {r: {"file": r + ".pt", "dropout": item["dropout"]} for r, item in meta["models"].items()}
    models = load_models(trained, entries, device)
    batch = lambda rows: data.batch(ix[rows], device, meta["input"])
    size = meta["training_config"]["global"]["inference_batch_size"]
    g, experts = predict_logits(models, batch, membership, len(ix), size)
    recipe, threshold = fit_recipe(g, experts, membership, data.labels[ix], cfg,
                                   regional=design(meta["system"])["regional"], tune_weights=tune_weights,
                                   random_control=meta["system"] == "random-sup")
    save_bundle(dest, trained, meta, data.path / "normalization.npz", recipe, threshold)
    print(f"Fitted on validation. Operating threshold {threshold:.8g}", flush=True)


def run(args):
    from pathgn_io import read_json
    from .runtime import Dataset, device_for
    calibrate(Dataset(args.data), args.trained, read_json(args.config), device_for(args.device),
              args.out, tune_weights=args.tune_weights)
