"""Case-disjoint validation, checkpoint selection and shock-weighted local training."""

import numpy as np
from local_models import GROUP, features, tile_blocks
from scipy.special import expit

SWAP_IN = np.array([0, 3, 5, 1, 6, 2, 4, 7])
SWAP_OUT = np.arange(GROUP**2).reshape(GROUP, GROUP).T.ravel()
CHECK_EVERY, PATIENCE, MIN_GAIN = 250, 8, 0.002
RESTARTS = (3761, 5521, 7837)


def rows(tiles, halos, field_scale=None):
    blocks = tile_blocks(tiles)
    means = blocks.mean(axis=-1)
    x, scale = features(halos)
    if field_scale is None:
        field_scale = np.max(scale, axis=(0, 1, 2))[..., 0]
    active = scale[..., 0] > 1e-5
    jump = (scale[..., 0] / field_scale)[active]
    y = (blocks - means[..., None])[active] / scale[active]
    # Weighted normalized-shape MSE equals field-scaled fine-cell MSE on active rows.
    return (x[active], y, jump**2), field_scale


def activation(s, raw):
    if raw is None:
        return np.tanh(s)
    a, c, d, r = raw
    b = 0.02 + np.logaddexp(0.0, r)
    return s * (a + s * (c + d * s)) / (1 + b * s * s)


def backward(s, h, g, raw):
    if raw is None:
        return g * (1 - h * h), None
    a, c, d, r = raw
    b = 0.02 + np.logaddexp(0.0, r)
    ss = s * s
    g = g / (1 + b * ss)
    dx = g * (a + 2 * c * s + 3 * d * ss - 2 * b * s * h)
    ds = g * s
    ds2 = ds * s
    grad = np.stack(
        (
            ds.sum(axis=0),
            ds2.sum(axis=0),
            (ds2 * s).sum(axis=0),
            -(ds2 * h).sum(axis=0) * expit(r),
        )
    )
    return dx, grad


def forward(x, params):
    w, bias, out, *extra = params
    pre = np.concatenate((x, x[:, SWAP_IN]), axis=0) @ w + bias
    h = activation(pre, extra[0] if extra else None)
    half = len(x)
    out = out - out.mean(axis=1, keepdims=True)
    return h[:half] @ out + h[half:] @ out[:, SWAP_OUT], (pre, h, out)


def loss(data, params):
    x, y, wt = data
    pred, _ = forward(x, params)
    mse = np.mean((pred - y) ** 2, axis=1)
    flat = np.mean(y**2, axis=1)
    return float(np.sqrt(np.dot(wt, mse) / np.dot(wt, flat)))


def minibatch_grad(x, y, params):
    pred, (pre, h, out) = forward(x, params)
    err = (pred - y) * (2 / pred.size)
    go = np.concatenate((err @ out.T, err[:, SWAP_OUT] @ out.T), axis=0)
    back, activation_grad = backward(pre, h, go, params[3] if len(params) > 3 else None)
    grad_out = h[: len(x)].T @ err + h[len(x) :].T @ err[:, SWAP_OUT]
    grad = [
        x.T @ back[: len(x)] + x[:, SWAP_IN].T @ back[len(x) :],
        back.sum(axis=0),
        grad_out - grad_out.mean(axis=1, keepdims=True),
    ]
    if activation_grad is not None:
        grad.append(activation_grad)
    return grad


def train_one(train, validation, train_monitor, kind, seed):
    rng = np.random.default_rng(seed)
    hidden = 8  # Eight independent channels plus eight tied transposes.
    params = [
        rng.normal(0, 0.45, (8, hidden)),
        rng.normal(0, 0.1, hidden),
        rng.normal(0, 0.03, (hidden, GROUP**2)),
    ]
    if kind == "rational":
        params.append(np.tile(np.array([1.0, 0.0, 0.15, -0.45])[:, None], (1, hidden)))
    first, second = [[np.zeros_like(p) for p in params] for _ in range(2)]
    x, y, wt = train
    cdf = np.cumsum(wt)
    history = []
    best, progress = np.inf, np.inf
    stale, reductions = 0, 0
    lr = 0.004
    for step in range(50001):
        if step % CHECK_EVERY == 0:
            score = loss(validation, params)
            history.append([step, loss(train_monitor, params), score, lr])
            if score < best:
                best, best_step, checkpoint = score, step, [p.copy() for p in params]
            if score < progress * (1 - MIN_GAIN):
                progress, stale = score, 0
            else:
                stale += 1
            if step >= 3000 and stale >= PATIENCE:
                if reductions == 2:
                    break
                lr *= 0.3
                reductions += 1
                stale = 0
                progress = best
        idx = np.searchsorted(cdf, rng.random(256) * cdf[-1])
        grads = minibatch_grad(x[idx], y[idx], params)
        for p, m, v, g in zip(params, first, second, grads):
            m *= 0.9
            m += 0.1 * g
            v *= 0.999
            v += 0.001 * g * g
            p -= (
                lr
                * np.sqrt(1 - 0.999 ** (step + 1))
                / (1 - 0.9 ** (step + 1))
                * m
                / (np.sqrt(v) + 1e-8)
            )
    else:
        raise RuntimeError(
            f"{kind} seed {seed} is still improving at the training limit"
        )
    report = {
        "seed": seed,
        "best_step": best_step,
        "stopped_step": step,
        "best_validation": best,
        "history": history,
        "stopping_reason": "validation plateau",
        "learning_rate_reductions": reductions,
    }
    return checkpoint, report


def train_models(train, validation, test, *, kinds=("tanh", "rational")):
    # A fixed training monitor bounds logging cost. Validation and test use all active rows.
    rng = np.random.default_rng(123)
    idx = rng.choice(len(train[0]), size=8192, replace=False)
    monitor = tuple(a[idx] for a in train)
    weights, details = {}, {}
    for kind in kinds:
        records = []
        best = np.inf
        for seed in RESTARTS:
            params, record = train_one(train, validation, monitor, kind, seed)
            records.append(record)
            print(
                kind,
                seed,
                "stopped",
                record["stopped_step"],
                "best",
                record["best_step"],
                "validation",
                round(record["best_validation"], 5),
                flush=True,
            )
            if record["best_validation"] < best:
                best, chosen, best_seed = record["best_validation"], params, seed
        w, bias, out, *extra = chosen
        out = out - out.mean(axis=1, keepdims=True)
        weights[kind + "_w"] = np.concatenate((w, w[SWAP_IN]), axis=1)
        weights[kind + "_bias"] = np.tile(bias, 2)
        weights[kind + "_out"] = np.vstack((out, out[:, SWAP_OUT]))
        if extra:
            coeff = extra[0].copy()
            coeff[3] = 0.02 + np.logaddexp(0.0, coeff[3])
            weights["rational_coeff"] = np.tile(coeff, (1, 2))
        # Top quartile of held-out jumps by normalized stencil amplitude.
        near_shock = test[2] >= np.quantile(test[2], 0.75)
        details[kind] = {
            "selected_seed": best_seed,
            "best_validation": best,
            "test_score": loss(test, chosen),
            "strong_jump_test_score": loss(tuple(a[near_shock] for a in test), chosen),
            "free_parameter_entries": sum(p.size for p in chosen),
            "starts": records,
        }
    selected = min(details, key=lambda k: details[k]["best_validation"])
    return weights, {
        "selected": selected,
        "methods": details,
        "check_interval": CHECK_EVERY,
        "patience_checks": PATIENCE,
        "relative_minimum_gain": MIN_GAIN,
        "history_columns": [
            "update",
            "training_monitor",
            "validation",
            "learning_rate",
        ],
    }
