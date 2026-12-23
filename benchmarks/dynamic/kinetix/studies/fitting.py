"""Predictive TISED response families and binomial calibration (Appendix B.2)."""

from itertools import product

import numpy as np
from scipy.optimize import minimize, minimize_scalar
from scipy.special import expit

from robotics_bench.dynamic.kinetix.protocol import normalize_mapping


# Fixed before calibration. Hardware validation outcomes never select a family.
LOGISTIC_QUALITY_TASKS = {"catapult", "trampoline", "mjc_half_cheetah", "mjc_walker"}


def _nll(probabilities, wins, trials):
    p = np.clip(probabilities, 1e-12, 1 - 1e-12)
    return float(-np.sum(wins * np.log(p) + (trials - wins) * np.log1p(-p)))


def _multistart(objective, starts, bounds):
    fits = (
        minimize(
            objective,
            start,
            method="L-BFGS-B",
            bounds=bounds,
            options={"maxiter": 2000, "ftol": 1e-12},
        )
        for start in starts
    )
    fit = min(
        (f for f in fits if f.success and np.isfinite(f.fun)),
        key=lambda f: f.fun,
        default=None,
    )
    if fit is None:
        raise RuntimeError("Binomial calibration did not converge")
    return fit.x.tolist()


def _quality(alpha, model):
    if model["kind"] == "constant":
        return np.full_like(alpha, model["anchor"], dtype=float)
    return model["saturation_probability"] * expit(
        model["steepness"] * (alpha - model["midpoint"])
    )


def _fit_quality(task, alpha, wins, trials):
    if task not in LOGISTIC_QUALITY_TASKS:
        return {"kind": "constant", "anchor": float(wins.sum() / trials.sum())}

    def objective(parameters):
        ceiling, k, center = parameters
        return _nll(ceiling * expit(k * (alpha - center)), wins, trials)

    ceiling, k, center = _multistart(
        objective,
        product([max(wins / trials)], (1, 5, 15, 30, 60), (-0.2, 0, 0.2, 0.4, 0.8)),
        [(1e-6, 1), (0.01, 100), (-2, 2)],
    )
    return {
        "kind": "logistic",
        "saturation_probability": ceiling,
        "steepness": k,
        "midpoint": center,
        "anchor": float(ceiling * expit(k * (1 - center))),
    }


def _logistic_delay(delays, anchor, floor, k, center):
    # Normalize the sigmoid so the fitted success probability at D=0 is Q(1).
    return floor + (anchor - floor) * expit(k * (center - delays)) / expit(k * center)


def _fit_fine_delay(task, delays, wins, trials, anchor):
    if task == "grasp_easy":
        floor, k, center = _multistart(
            lambda p: _nll(_logistic_delay(delays, anchor, *p), wins, trials),
            product((0.1, 0.2, 0.3), (0.05, 0.1, 0.2, 0.5), (5, 15, 30, 60)),
            [(0, max(0, anchor - 1e-6)), (1e-4, 2), (0, 2 * delays[-1])],
        )
        return {
            "kind": "logistic",
            "floor_probability": floor,
            "steepness_per_ms": k,
            "midpoint_ms": center,
        }

    # Bound the endpoint probability, allowing either sign for the slope.
    def objective(end):
        return _nll(anchor + (end - anchor) * delays / delays[-1], wins, trials)

    bounds = (1e-9, 1 - 1e-9)
    fit = minimize_scalar(
        objective, bounds=bounds, method="bounded", options={"xatol": 1e-12}
    )
    if not fit.success:
        raise RuntimeError("Linear delay calibration did not converge")
    end = min(*bounds, fit.x, key=objective)
    return {"kind": "linear", "slope_per_ms": float((end / anchor - 1) / delays[-1])}


def _retention(delay, model):
    anchor = model["anchor_probability"]
    if model["kind"] == "linear":
        return 1 + model["slope_per_ms"] * delay
    if model["kind"] == "logistic":
        return (
            _logistic_delay(
                delay,
                anchor,
                model["floor_probability"],
                model["steepness_per_ms"],
                model["midpoint_ms"],
            )
            / anchor
        )
    if model["kind"] == "effective_delay_grid":
        return (
            np.interp(delay, model["delays_ms"], model["observed_probabilities"])
            / anchor
        )
    raise ValueError(f"Unknown delay model: {model['kind']}")


def _counts(rows):
    return (
        np.array([r["successes"] for r in rows]),
        np.array([r["episodes"] for r in rows]),
    )


def fit_task_model(cells, *, task, ada_latencies, modes=("fine",)):
    """Fit quality on the shared Ada axis, then freeze its s=5 anchor for fine delay."""
    quality = sorted(
        (r for r in cells if r["role"] == "quality"), key=lambda r: r["sampling_steps"]
    )
    if [r["sampling_steps"] for r in quality] != list(range(1, 6)) or any(
        r["effective_latency_ms"] != 0 for r in quality
    ):
        raise ValueError("Calibration requires one complete zero-delay s=1..5 grid")
    ada = np.asarray(ada_latencies, dtype=float)
    if (
        ada.shape != (5,)
        or not np.isfinite(ada).all()
        or np.any(ada < 0)
        or ada[-1] <= 0
    ):
        raise ValueError(
            "Ada reference requires five latencies and a positive s=5 time"
        )
    alpha = ada / ada[-1]
    wins, trials = _counts(quality)
    if wins[-1] == 0:
        raise ValueError(
            "Delay response is unidentifiable with zero s=5 baseline success"
        )
    observed = wins / trials
    quality_model = _fit_quality(task, alpha, wins, trials)
    quality_model["calibration_rmse"] = float(
        np.sqrt(np.mean((_quality(alpha, quality_model) - observed) ** 2))
    )
    delay_models = {}
    for mode in modes:
        calibration = sorted(
            (r for r in cells if r["role"] == "calibration" and r["mode"] == mode),
            key=lambda r: r["effective_latency_ms"],
        )
        delays = np.array([r["effective_latency_ms"] for r in calibration], dtype=float)
        if len(delays) < 3 or delays[0] != 0 or len(set(delays)) != len(delays):
            raise ValueError("Calibration requires distinct delays including zero")
        if any(r["sampling_steps"] != 5 for r in calibration):
            raise ValueError("Delay calibration requires fixed s=5")
        successes, counts = _counts(calibration)
        if successes[0] != wins[-1] or counts[0] != trials[-1]:
            raise ValueError("Zero-delay calibration anchor differs from quality data")
        rates = successes / counts
        if mode == "fine":
            anchor = quality_model["anchor"]
            model = _fit_fine_delay(task, delays, successes, counts, anchor)
        else:
            anchor = float(observed[-1])
            model = {"kind": "effective_delay_grid"}
        model.update(
            delays_ms=delays.tolist(),
            observed_probabilities=rates.tolist(),
            anchor_probability=anchor,
            largest_upward_change=float(max(0.0, np.diff(rates).max())),
        )
        predicted = anchor * _retention(delays, model)
        model["calibration_rmse"] = float(np.sqrt(np.mean((predicted - rates) ** 2)))
        model["requires_review"] = (
            model["calibration_rmse"] > 0.1 or model["largest_upward_change"] > 0.1
        )
        delay_models[mode] = model
    return {
        "quality_steps": list(range(1, 6)),
        "quality_probabilities": observed.tolist(),
        "reference_alpha": alpha.tolist(),
        "quality_model": quality_model,
        "delay_models": delay_models,
    }


def predict_success(model, mode, sampling_steps, latency_ms):
    mode = normalize_mapping(mode)
    sampling_steps = np.asarray(sampling_steps, dtype=float)
    latency = np.asarray(latency_ms, dtype=float)
    if np.any((sampling_steps < 1) | (sampling_steps > 5)) or np.any(latency < 0):
        raise ValueError(
            "Prediction is restricted to the calibrated sampling-step/delay domain"
        )
    delay = model["delay_models"][mode]
    effective = (
        np.rint(latency / (1000 / 30)) * (1000 / 30) if mode == "coarse" else latency
    )
    if np.any(effective > max(delay["delays_ms"]) + 1e-8):
        raise ValueError("Prediction would extrapolate beyond delay calibration")
    # Interpolate the hardware coordinate only for fractional plotting points.
    alpha = np.interp(sampling_steps, model["quality_steps"], model["reference_alpha"])
    quality = _quality(alpha, model["quality_model"])
    result = np.clip(quality * _retention(effective, delay), 0, 1)
    return float(result) if result.ndim == 0 else result


def build_plot_data(study, models):
    """Freeze every plotted prediction, including non-integer visualization points."""
    sampling_steps = np.linspace(1, 5, 801)
    data = {}
    for task, model in models.items():
        data[task] = {
            "sampling_steps": sampling_steps.tolist(),
            "quality_success": predict_success(
                model, "fine", sampling_steps, 0
            ).tolist(),
            "modes": {},
        }
        for mode in model["delay_models"]:
            delays = np.linspace(0, max(model["delay_models"][mode]["delays_ms"]), 801)
            curves = {
                "requested_delays_ms": delays.tolist(),
                "delay_success": predict_success(model, mode, 5, delays).tolist(),
                "hardware_success": {},
            }
            for hardware, values in study["hardware_profiles"].items():
                latency = np.interp(
                    sampling_steps, range(1, 6), [values[str(s)] for s in range(1, 6)]
                )
                curves["hardware_success"][hardware] = predict_success(
                    model, mode, sampling_steps, latency
                ).tolist()
            data[task]["modes"][mode] = curves
    return data
