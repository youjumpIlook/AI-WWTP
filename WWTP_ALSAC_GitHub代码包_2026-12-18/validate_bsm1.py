"""Reproducible BSM1 open-loop validation against official reference results.

This script validates the plant model only. It is not an RL environment and does
not train or evaluate SAC/AL-SAC. Official BSM1 input files are converted with
the column mapping in influent_files/convert.m. Dynamic simulations use a
1-minute integration step and the official 15-minute, zero-order-hold evaluation
window. Rain and storm cases receive a 14-day dry-weather initialization.
"""
from __future__ import annotations

import argparse
import csv
import hashlib
import importlib.metadata as md
import json
import math
import time
from pathlib import Path

import numpy as np
from bsm2_python import BSM1OL

ROOT = Path(__file__).resolve().parent
DEFAULT_OFFICIAL = ROOT / "official_BSM1"
DEFAULT_OUT = ROOT / "validation_results"
MINUTE = 1 / 1440
QUARTER_HOUR = 1 / 96
ASM_NAMES = [
    "SI", "SS", "XI", "XS", "XBH", "XBA", "XP", "SO", "SNO", "SNH",
    "SND", "XND", "SALK", "TSS", "Q", "TEMP", "SD1", "SD2", "SD3", "XD4", "XD5",
]

# Exact endpoint values distributed in upstream tests/bsm1_ol_test.py. Rounded
# values independently appear in official Results/openloop_ss.pdf.
STEADY_EFFLUENT_REF = np.array([
    30.0000000000000, 0.889492799653682, 4.39182747787874,
    0.188440413683379, 9.78152406404732, 0.572507856962265,
    1.72830016782928, 0.490943515687561, 10.4152201204309,
    1.73333146817512, 0.688280004678034, 0.0134804685779854,
    4.12557938198182, 12.4969499853007, 18061, 15, 0, 0, 0, 0, 0,
])
STEADY_HEIGHT_REF = 0.447178539974702
STEADY_TSS_REF = np.array([
    12.4969498996665, 18.1132132624131, 29.5402273766893,
    68.9780506740299, 356.074706190146, 356.074706190149,
    356.074706190151, 356.074706190154, 356.074706190157,
    6393.98442118288,
])

# Official Results/openloop_dyn.pdf. Averages are flow-weighted except flow,
# EQI and energy, which are time averages. Violation durations are days.
DYNAMIC_REF = {
    "dry": {
        "flow": 18061.3325, "SI": 30, "SS": 0.97352, "XI": 4.5794,
        "XS": 0.22285, "XBH": 10.2208, "XBA": 0.54217, "XP": 1.7572,
        "SO": 0.74639, "SNO": 8.8238, "SNH": 4.7589, "SND": 0.72901,
        "XND": 0.015691, "SALK": 4.4562, "TSS": 12.9917, "TN": 15.5686,
        "EQI": 6690.1049, "AE": 3341.3867, "PE": 388.17, "ME": 240,
        "SNH95": 8.8818, "TN95": 18.5332, "TSS95": 15.7415,
        "TN_violation_days": 0.57292, "SNH_violation_days": 4.375,
        "TSS_violation_days": 0.0,
    },
    "rain": {
        "flow": 23808.1775, "SI": 22.8388, "SS": 1.1343, "XI": 5.6388,
        "XS": 0.34475, "XBH": 12.8565, "XBA": 0.64285, "XP": 2.068,
        "SO": 0.8471, "SNO": 6.9597, "SNH": 4.9819, "SND": 0.8156,
        "XND": 0.023595, "SALK": 5.1431, "TSS": 16.1632, "TN": 14.3231,
        "EQI": 8935.2016, "AE": 3341.3867, "PE": 388.17, "ME": 240,
        "SNH95": 9.4632, "TN95": 17.79, "TSS95": 21.6868,
        "TN_violation_days": 0.30208, "SNH_violation_days": 4.4271,
        "TSS_violation_days": 0.0,
    },
    "storm": {
        "flow": 20658.1003, "SI": 26.2999, "SS": 1.1129, "XI": 5.6369,
        "XS": 0.3226, "XBH": 11.8801, "XBA": 0.58845, "XP": 1.9137,
        "SO": 0.76351, "SNO": 7.481, "SNH": 5.3493, "SND": 0.80342,
        "XND": 0.022646, "SALK": 4.8722, "TSS": 15.2564, "TN": 15.107,
        "EQI": 8021.7327, "AE": 3341.3867, "PE": 388.17, "ME": 240,
        "SNH95": 9.78, "TN95": 18.7193, "TSS95": 20.7868,
        "TN_violation_days": 0.59375, "SNH_violation_days": 4.5104,
        "TSS_violation_days": 0.010417,
    },
}

METRIC_UNITS = {
    "flow": "m3/d", "SI": "g COD/m3", "SS": "g COD/m3", "XI": "g COD/m3",
    "XS": "g COD/m3", "XBH": "g COD/m3", "XBA": "g COD/m3", "XP": "g COD/m3",
    "SO": "g -COD/m3", "SNO": "g N/m3", "SNH": "g N/m3", "SND": "g N/m3",
    "XND": "g N/m3", "SALK": "mol HCO3/m3", "TSS": "g SS/m3", "TN": "g N/m3",
    "EQI": "kg pollution units/d", "AE": "kWh/d", "PE": "kWh/d", "ME": "kWh/d",
    "SNH95": "g N/m3", "TN95": "g N/m3", "TSS95": "g SS/m3",
    "TN_violation_days": "d", "SNH_violation_days": "d", "TSS_violation_days": "d",
}


def sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for block in iter(lambda: f.read(1024 * 1024), b""):
            h.update(block)
    return h.hexdigest()


def write_json(path: Path, value: object) -> None:
    path.write_text(json.dumps(value, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")


def write_comparison(path: Path, rows: list[dict]) -> None:
    fields = ["metric", "unit", "actual", "reference", "abs_error", "rel_error", "rtol", "atol", "pass"]
    with path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)


def compare_metrics(actual: dict[str, float], reference: dict[str, float]) -> tuple[list[dict], bool]:
    """Apply tolerances frozen before running dynamic cases.

    Continuous metrics: rtol=10%, atol=max(0.001, 1% of reference magnitude).
    Violation durations: rtol=10%, atol=0.25 day. These are project acceptance
    tolerances, not tolerances claimed by the official BSM1 report.
    """
    rows = []
    all_pass = True
    for metric, ref in reference.items():
        value = float(actual[metric])
        is_violation = metric.endswith("violation_days")
        atol = 0.25 if is_violation else max(0.001, 0.01 * abs(ref))
        rtol = 0.10
        passed = math.isclose(value, ref, rel_tol=rtol, abs_tol=atol)
        all_pass &= passed
        rows.append({
            "metric": metric, "unit": METRIC_UNITS[metric], "actual": value,
            "reference": ref, "abs_error": value - ref,
            "rel_error": (value - ref) / ref if ref else None,
            "rtol": rtol, "atol": atol, "pass": passed,
        })
    return rows, all_pass


def load_official(path: Path) -> np.ndarray:
    """Convert official 16-column BSM1 influent to bsm2-python's 22 columns."""
    raw = np.loadtxt(path)
    if raw.shape[1] != 16:
        raise ValueError(f"Expected 16 official columns, got {raw.shape} in {path}")
    temperature = np.full((raw.shape[0], 1), 15.0)
    dummy = np.zeros((raw.shape[0], 5))
    return np.column_stack([raw, temperature, dummy])


def convert_compact_influent(path: Path) -> np.ndarray:
    """Apply the official convert.m mapping to 10-column dynamic ASCII data."""
    a = np.loadtxt(path)
    if a.shape[1] != 10:
        raise ValueError(f"Expected 10 compact columns, got {a.shape} in {path}")
    m = a.shape[0]
    full = np.column_stack([
        a[:, 0], a[:, 6], a[:, 1], a[:, 4], a[:, 3], a[:, 2],
        np.zeros((m, 4)), a[:, 5], a[:, 7], a[:, 8], np.full(m, 7.0),
        0.75 * (a[:, 2] + a[:, 3] + a[:, 4]), a[:, 9],
        np.full(m, 15.0), np.zeros((m, 5)),
    ])
    return full


def with_endpoint(data: np.ndarray) -> np.ndarray:
    """Append one influent sample to avoid the upstream numeric-timestep edge bug."""
    endpoint = data[-1:].copy()
    endpoint[0, 0] += QUARTER_HOUR
    return np.vstack([data, endpoint])


def linearize_influent(data: np.ndarray, timestep: float) -> np.ndarray:
    """Match the official openloop.mdl FromWorkspace interpolation setting."""
    grid = np.arange(0, data[-1, 0] + 0.5 * timestep, timestep)
    return np.column_stack([np.interp(grid, data[:, 0], data[:, j]) for j in range(data.shape[1])])


def run_model(
    data: np.ndarray, endtime: float, eval_start: float, timestep: float = MINUTE,
    steady_model: BSM1OL | None = None,
) -> BSM1OL:
    # Official openloop.mdl enables input interpolation; bsm2-python otherwise
    # selects the latest influent sample (zero-order hold).
    data = linearize_influent(data, timestep)
    # Stop before the nominal end, yielding a complete timesteps array and
    # avoiding a last-bit floating-point mismatch in numpy.arange.
    stop = endtime - 2 * timestep
    model = BSM1OL(
        data_in=with_endpoint(data), timestep=timestep, endtime=stop,
        tempmodel=False, activate=False,
    )
    # Set the exact evaluation interval after construction; custom metrics below
    # use the same interval and are independent of the package's default window.
    model.evaltime = np.array([eval_start, model.simtime[-1]])
    model.eval_idx = np.array([
        np.where(model.simtime <= model.evaltime[0])[0][-1],
        np.where(model.simtime <= model.evaltime[1])[0][-1],
    ])
    if steady_model is not None:
        # Transfer the actual dynamic state, not only the final effluent. The
        # installed default reactor state is ones and is not a BSM1 steady state.
        for name in ["reactor1", "reactor2", "reactor3", "reactor4", "reactor5"]:
            getattr(model, name).y0 = getattr(steady_model, name).y0.copy()
        model.settler.ys0 = steady_model.settler.ys0.copy()
        for name in [
            "y_in1", "y_out1", "y_out2", "y_out3", "y_out4", "y_out5",
            "y_out5_r", "ys_in", "ys_out", "ys_eff",
        ]:
            setattr(model, name, getattr(steady_model, name).copy())
    for i in range(len(model.simtime)):
        model.step(i)
    return model


def evaluation_indices(model: BSM1OL, start: float) -> np.ndarray:
    t = model.simtime
    on_grid = np.isclose(t / QUARTER_HOUR, np.round(t / QUARTER_HOUR), atol=1e-6)
    return np.flatnonzero(on_grid & (t >= start - 1e-8))


def dynamic_metrics(model: BSM1OL, start: float) -> tuple[dict[str, float], np.ndarray, np.ndarray]:
    idx = evaluation_indices(model, start)
    eff = model.ys_eff_all[idx]
    q = eff[:, 14]
    tn = model.performance.advanced_quantities(eff, components=("totalN",))[:, 0]
    eqi = model.eqi_all[idx]
    perf = model.perf_factors_all[idx]
    # Every exported sample represents one 15-minute zero-order-hold interval.
    duration_days = len(idx) * QUARTER_HOUR
    if not math.isclose(duration_days, 7.0, abs_tol=1e-6):
        raise AssertionError(f"Evaluation duration is {duration_days}, expected 7 days")
    metrics = {"flow": float(np.mean(q))}
    for j, name in enumerate(ASM_NAMES[:14]):
        if name == "Q":
            continue
        metrics[name] = float(np.sum(eff[:, j] * q) / np.sum(q))
    metrics.update({
        "TN": float(np.sum(tn * q) / np.sum(q)),
        "EQI": float(np.mean(eqi)),
        "PE": float(np.mean(perf[:, 0])),
        "AE": float(np.mean(perf[:, 1])),
        "ME": float(np.mean(perf[:, 2])),
        "SNH95": float(np.percentile(eff[:, 9], 95)),
        "TN95": float(np.percentile(tn, 95)),
        "TSS95": float(np.percentile(eff[:, 13], 95)),
        "TN_violation_days": float(np.count_nonzero(tn > 18) * QUARTER_HOUR),
        "SNH_violation_days": float(np.count_nonzero(eff[:, 9] > 4) * QUARTER_HOUR),
        "TSS_violation_days": float(np.count_nonzero(eff[:, 13] > 30) * QUARTER_HOUR),
    })
    return metrics, idx, tn


def export_dynamic_series(path: Path, model: BSM1OL, idx: np.ndarray, tn: np.ndarray) -> None:
    eff = model.ys_eff_all[idx]
    perf = model.perf_factors_all[idx]
    header = ["time_day"] + ASM_NAMES + ["TN", "EQI", "PE_kWh_d", "AE_kWh_d", "ME_kWh_d", "sludge_height_m"]
    with path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.writer(f)
        writer.writerow(header)
        for k, i in enumerate(idx):
            writer.writerow([
                model.simtime[i], *eff[k], tn[k], model.eqi_all[i],
                perf[k, 0], perf[k, 1], perf[k, 2], model.sludge_height_all[i],
            ])


def run_steady_model(official: Path) -> BSM1OL:
    data = load_official(official / "influent_files" / "constinfluent.ascii")
    model = BSM1OL(data_in=data, timestep=QUARTER_HOUR, endtime=200, tempmodel=False, activate=False)
    for i in range(len(model.simtime)):
        model.step(i)
    return model


def validate_steady(official: Path, out: Path) -> dict:
    started = time.perf_counter()
    model = run_steady_model(official)
    rows = []
    for name, actual, ref in zip(ASM_NAMES, model.ys_eff, STEADY_EFFLUENT_REF):
        passed = math.isclose(float(actual), float(ref), rel_tol=1e-5, abs_tol=1e-5)
        rows.append({"metric": f"effluent_{name}", "unit": "ASM1 state", "actual": float(actual),
                     "reference": float(ref), "abs_error": float(actual - ref),
                     "rel_error": float((actual - ref) / ref) if ref else None,
                     "rtol": 1e-5, "atol": 1e-5, "pass": passed})
    for name, actual, ref in [("sludge_height", model.sludge_height, STEADY_HEIGHT_REF)] + [
        (f"settler_TSS_layer_{j + 1}", a, r) for j, (a, r) in enumerate(zip(model.ys_tss_internal, STEADY_TSS_REF))
    ]:
        passed = math.isclose(float(actual), float(ref), rel_tol=1e-5, abs_tol=1e-5)
        rows.append({"metric": name, "unit": "m" if name == "sludge_height" else "g SS/m3",
                     "actual": float(actual), "reference": float(ref), "abs_error": float(actual - ref),
                     "rel_error": float((actual - ref) / ref) if ref else None,
                     "rtol": 1e-5, "atol": 1e-5, "pass": passed})
    passed = all(r["pass"] for r in rows)
    write_comparison(out / "steady_comparison.csv", rows)
    summary = {
        "case": "E01_openloop_steady", "status": "PASS" if passed else "FAIL",
        "package_version": md.version("bsm2-python"), "integration_step_days": QUARTER_HOUR,
        "endtime_days": 200, "runtime_seconds": time.perf_counter() - started,
        "reference": "official Results/openloop_ss.pdf; exact values in upstream tests/bsm1_ol_test.py",
        "rtol": 1e-5, "atol": 1e-5,
        "max_abs_effluent_error": float(np.max(np.abs(model.ys_eff - STEADY_EFFLUENT_REF))),
        "sludge_height": float(model.sludge_height),
        "effluent": dict(zip(ASM_NAMES, map(float, model.ys_eff))),
        "settler_tss": list(map(float, model.ys_tss_internal)),
    }
    write_json(out / "steady_summary.json", summary)
    return summary


def validate_dynamic(weather: str, official: Path, out: Path, timestep: float = MINUTE) -> dict:
    started = time.perf_counter()
    steady_model = run_steady_model(official)
    dry = convert_compact_influent(official / "influent_files" / "dryinfluent.ascii")
    if weather == "dry":
        data = dry
        endtime, eval_start = 14.0, 7.0
        initialization = "200-day constant-influent stabilization, then dry weather"
    else:
        wet = convert_compact_influent(official / "influent_files" / f"{weather}influent.ascii")
        wet[:, 0] += 14.0
        data = np.vstack([dry, wet])
        endtime, eval_start = 28.0, 21.0
        initialization = "200-day constant-influent stabilization, then 14-day dry-weather initialization"
    model = run_model(data, endtime, eval_start, timestep=timestep, steady_model=steady_model)
    actual, idx, tn = dynamic_metrics(model, eval_start)
    rows, passed = compare_metrics(actual, DYNAMIC_REF[weather])
    write_comparison(out / f"{weather}_comparison.csv", rows)
    export_dynamic_series(out / f"{weather}_evaluation_timeseries.csv", model, idx, tn)
    summary = {
        "case": f"E02_openloop_dynamic_{weather}",
        "status": "PASS_PROVISIONAL" if passed else "FAIL_PROVISIONAL",
        "package_version": md.version("bsm2-python"),
        "integration_step_days": timestep, "evaluation_step_days": QUARTER_HOUR,
        "evaluation_window_days": [eval_start, endtime], "evaluation_samples": len(idx),
        "initialization": initialization, "runtime_seconds": time.perf_counter() - started,
        "influent_interpolation": "linear on integration grid (official openloop.mdl Interpolate=on)",
        "reference": "official Results/openloop_dyn.pdf",
        "acceptance": "project provisional: continuous rtol=0.10, atol=max(0.001,1% reference); violation atol=0.25 d",
        "metrics": actual, "all_metrics_pass": passed,
        "note": "Aggregate validation, not an official full-trajectory equivalence certificate.",
    }
    write_json(out / f"{weather}_summary.json", summary)
    return summary


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--case", choices=["steady", "dry", "rain", "storm", "dynamic", "all"], default="all")
    parser.add_argument("--official-dir", type=Path, default=DEFAULT_OFFICIAL)
    parser.add_argument("--output-dir", type=Path, default=DEFAULT_OUT)
    parser.add_argument("--timestep-minutes", type=float, default=1.0,
                        help="Dynamic integration step in minutes; evaluation remains 15 minutes")
    args = parser.parse_args()
    official = args.official_dir.resolve()
    out = args.output_dir.resolve()
    out.mkdir(parents=True, exist_ok=True)
    if not official.exists():
        raise FileNotFoundError(f"Official BSM1 directory not found: {official}")
    cases = ["steady", "dry", "rain", "storm"] if args.case == "all" else (
        ["dry", "rain", "storm"] if args.case == "dynamic" else [args.case]
    )
    summaries = []
    for case in cases:
        print(f"RUN {case}", flush=True)
        summary = validate_steady(official, out) if case == "steady" else validate_dynamic(
            case, official, out, timestep=args.timestep_minutes / 1440
        )
        summaries.append(summary)
        print(json.dumps({"case": case, "status": summary["status"], "runtime_seconds": summary["runtime_seconds"]}), flush=True)
    write_json(out / "run_manifest.json", {
        "cases": summaries,
        "official_directory": str(official),
        "official_input_sha256": {
            name: sha256(official / "influent_files" / f"{name}influent.ascii")
            for name in ["const", "dry", "rain", "storm"]
        },
        "package_versions": {p: md.version(p) for p in ["bsm2-python", "numpy", "scipy", "numba"]},
    })


if __name__ == "__main__":
    main()
