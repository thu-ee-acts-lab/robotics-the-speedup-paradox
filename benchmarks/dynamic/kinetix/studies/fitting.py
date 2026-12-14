"""Fit zero-delay quality G(s), delay response H(D), and their product."""

import math

from robotics_bench.dynamic.kinetix.protocol import normalize_mapping


def fit_task_model(cells):
    """Only quality/calibration cells enter fitting, even if other rows are passed."""
    import numpy as np
    from scipy.optimize import minimize

    quality = sorted(
        (row for row in cells if row["role"] == "quality"),
        key=lambda r: r["sampling_steps"],
    )
    if [row["sampling_steps"] for row in quality] != list(range(1, 6)):
        raise ValueError("Calibration requires one complete zero-delay s=1..5 grid")
    probabilities = [row["successes"] / row["episodes"] for row in quality]
    anchor = probabilities[-1]
    if anchor <= 0:
        raise ValueError(
            "Delay response is unidentifiable with zero s=5 baseline success"
        )
    delay_models = {}
    for mode in ("fine", "coarse"):
        calibration = sorted(
            (
                row
                for row in cells
                if row["role"] == "calibration" and row["mode"] == mode
            ),
            key=lambda r: r["effective_latency_ms"],
        )
        delays = np.array([r["effective_latency_ms"] for r in calibration], dtype=float)
        successes = np.array([r["successes"] for r in calibration], dtype=float)
        trials = np.array([r["episodes"] for r in calibration], dtype=float)
        if len(delays) < 3 or delays[0] != 0 or len(set(delays)) != len(delays):
            raise ValueError("Calibration requires distinct delays including zero")
        rates = successes / trials
        if rates[0] != anchor or trials[0] != quality[-1]["episodes"]:
            raise ValueError("Zero-delay calibration anchor differs from quality data")
        model = {
            "delays_ms": delays.tolist(),
            "observed_probabilities": rates.tolist(),
            "anchor_probability": anchor,
            "largest_upward_change": float(max(0.0, np.diff(rates).max())),
        }
        if mode == "coarse":
            model.update(kind="effective_delay_grid", calibration_rmse=0.0)
        else:

            def nll(predicted):
                predicted = np.clip(predicted, 1e-10, 1 - 1e-10)
                return float(
                    -np.sum(
                        successes * np.log(predicted)
                        + (trials - successes) * np.log1p(-predicted)
                    )
                )

            def objective(log_parameters):
                tau, power = np.exp(log_parameters)
                return nll(anchor / (1 + (delays / tau) ** power))

            candidates = [
                minimize(
                    objective,
                    np.log([30.0, power]),
                    method="L-BFGS-B",
                    bounds=[
                        (math.log(0.01), math.log(10000)),
                        (math.log(0.05), math.log(10)),
                    ],
                )
                for power in (0.5, 1.0, 2.0, 4.0)
            ]
            successful = [
                result
                for result in candidates
                if result.success and math.isfinite(result.fun)
            ]
            if not successful:
                raise RuntimeError("Delay model fitting did not converge")
            fit = min(successful, key=lambda result: result.fun)
            constant_aic, hill_aic = (
                2 * nll(np.full_like(rates, anchor)),
                2 * float(fit.fun) + 4,
            )
            if hill_aic + 2 < constant_aic:
                tau, power = np.exp(fit.x)
                predicted = anchor / (1 + (delays / tau) ** power)
                model.update(kind="hill", tau_ms=float(tau), exponent=float(power))
            else:
                predicted = np.full_like(rates, anchor)
                model.update(kind="constant")
            model.update(
                constant_aic=constant_aic,
                hill_aic=hill_aic,
                calibration_rmse=float(np.sqrt(np.mean((predicted - rates) ** 2))),
            )
        model["requires_review"] = (
            model["calibration_rmse"] > 0.1 or model["largest_upward_change"] > 0.1
        )
        delay_models[mode] = model
    return {
        "quality_steps": list(range(1, 6)),
        "quality_probabilities": probabilities,
        "quality_interpolation": "shape-preserving PCHIP; no monotonicity constraint",
        "delay_models": delay_models,
    }


def predict_success(model, mode, sampling_steps, latency_ms):
    import numpy as np
    from scipy.interpolate import PchipInterpolator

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
    quality = PchipInterpolator(model["quality_steps"], model["quality_probabilities"])(
        sampling_steps
    )
    if delay["kind"] == "hill":
        factor = 1 / (1 + (effective / delay["tau_ms"]) ** delay["exponent"])
    elif delay["kind"] == "effective_delay_grid":
        factor = (
            np.interp(effective, delay["delays_ms"], delay["observed_probabilities"])
            / delay["anchor_probability"]
        )
    else:
        factor = np.ones_like(effective)
    result = np.clip(quality * factor, 0, 1)
    return float(result) if result.ndim == 0 else result


def build_plot_data(study, models):
    """Freeze every plotted prediction, including non-integer visualization points."""
    import numpy as np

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
        for mode in ("fine", "coarse"):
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
