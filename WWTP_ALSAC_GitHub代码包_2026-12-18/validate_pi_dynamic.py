"""Validate the adapted default BSM1 PI controller on official dynamic cases.

Protocol fixed before execution: 500-day constant-influent warm-up, a shared
14-day dry-weather noisy initialization, then independent 14-day dry/rain/storm
runs. The last 7 days are evaluated every 15 minutes with zero-order hold.
Acceptance is project-level and provisional, not official trajectory equivalence.
"""
from __future__ import annotations

import argparse
import csv
import importlib.metadata as md
import json
import math
import pickle
import time
from pathlib import Path

import numpy as np
from bsm2_python.bsm2.init import asm1init_bsm1 as asm_init
from bsm2_python.bsm2.init import settler1dinit_bsm2 as settler_init

from bsm1_closed_loop import OfficialBSM1CL, REACTORS
from validate_bsm1 import (
    ASM_NAMES, DEFAULT_OFFICIAL, METRIC_UNITS, MINUTE, QUARTER_HOUR,
    convert_compact_influent, evaluation_indices, linearize_influent,
    load_official, sha256, with_endpoint, write_comparison, write_json,
)

ROOT = Path(__file__).resolve().parent
DEFAULT_OUT = ROOT / "pi_dynamic_validation_results"

# Official Results/closedloop_dyn.pdf. EQI, AE, PE and OCI use updated BSM1
# definitions; original energy/OCI variants are retained as separate checks.
PI_DYNAMIC_REF = {
    "dry": {
        "flow": 18057.8774, "SI": 30, "SS": 0.88177, "XI": 4.5728,
        "XS": 0.20084, "XBH": 10.2314, "XBA": 0.57803, "XP": 1.7553,
        "SO": 1.9881, "SNO": 12.4199, "SNH": 2.5392, "SND": 0.70651,
        "XND": 0.01442, "SALK": 4.0409, "TSS": 13.0038,
        "TN": 16.9245, "COD": 48.2201, "BOD5": 2.7568,
        "EQI": 6123.0182, "SP": 2440.6056,
        "AE": 3698.3438, "PE": 241.0305, "ME": 240,
        "AE_original": 7241.3638, "PE_original": 1495.3651,
        "OCI": 16382.4026, "OCI_original": 21179.7571,
        "SNH95": 7.3902, "TN95": 20.2693, "TSS95": 15.7663,
        "TN_violation_days": 1.2813, "SNH_violation_days": 1.1979,
        "TSS_violation_days": 0.0, "COD_violation_days": 0.0,
        "BOD5_violation_days": 0.0,
    },
    "rain": {
        "flow": 23806.8789, "SI": 22.8353, "SS": 1.0294, "XI": 5.6285,
        "XS": 0.31107, "XBH": 12.8824, "XBA": 0.68536, "XP": 2.0617,
        "SO": 1.9918, "SNO": 9.1649, "SNH": 3.226, "SND": 0.78728,
        "XND": 0.021515, "SALK": 4.8606, "TSS": 16.1768,
        "TN": 14.7465, "COD": 45.4337, "BOD5": 3.4557,
        "EQI": 8184.7262, "SP": 2357.5863,
        "AE": 3671.3519, "PE": 285.264, "ME": 240,
        "AE_original": 7170.7408, "PE_original": 1937.7002,
        "OCI": 15984.5472, "OCI_original": 21136.3723,
        "SNH95": 8.0395, "TN95": 19.1429, "TSS95": 21.6967,
        "TN_violation_days": 0.77083, "SNH_violation_days": 1.8958,
        "TSS_violation_days": 0.0, "COD_violation_days": 0.0,
        "BOD5_violation_days": 0.0,
    },
    "storm": {
        "flow": 20654.9629, "SI": 26.2982, "SS": 0.9995, "XI": 5.6341,
        "XS": 0.28755, "XBH": 11.9051, "XBA": 0.63091, "XP": 1.9072,
        "SO": 1.9905, "SNO": 10.553, "SNH": 3.0622, "SND": 0.77656,
        "XND": 0.02043, "SALK": 4.4897, "TSS": 15.2737,
        "TN": 15.8676, "COD": 47.6626, "BOD5": 3.205,
        "EQI": 7220.724, "SP": 2605.4901,
        "AE": 3720.9174, "PE": 265.1984, "ME": 240,
        "AE_original": 7289.194, "PE_original": 1737.0437,
        "OCI": 17253.5664, "OCI_original": 22293.6884,
        "SNH95": 7.8033, "TN95": 20.1257, "TSS95": 20.7886,
        "TN_violation_days": 1.0938, "SNH_violation_days": 1.8854,
        "TSS_violation_days": 0.020833, "COD_violation_days": 0.0,
        "BOD5_violation_days": 0.0,
    },
}

PI_METRIC_UNITS = {
    **METRIC_UNITS,
    "COD": "g COD/m3", "BOD5": "g BOD5/m3", "SP": "kg SS/d",
    "AE_original": "kWh/d", "PE_original": "kWh/d",
    "OCI": "cost units/d", "OCI_original": "cost units/d",
    "COD_violation_days": "d", "BOD5_violation_days": "d",
}
ACCEPTANCE = {
    "continuous_rtol": 0.10,
    "continuous_atol": "max(0.001, 1% of reference magnitude)",
    "violation_duration_rtol": 0.10,
    "violation_duration_atol_days": 0.25,
}


def compare_pi_metrics(actual: dict[str, float], reference: dict[str, float]):
    """Apply the project tolerances frozen above; do not tune post hoc."""
    rows = []
    all_pass = True
    for metric, ref in reference.items():
        value = float(actual[metric])
        violation = metric.endswith("violation_days")
        atol = 0.25 if violation else max(0.001, 0.01 * abs(ref))
        passed = math.isclose(value, ref, rel_tol=0.10, abs_tol=atol)
        all_pass &= passed
        rows.append({
            "metric": metric, "unit": PI_METRIC_UNITS[metric],
            "actual": value, "reference": ref, "abs_error": value - ref,
            "rel_error": (value - ref) / ref if ref else None,
            "rtol": 0.10, "atol": atol, "pass": passed,
        })
    return rows, all_pass


def save_state(path: Path, state: dict) -> None:
    with path.open("wb") as handle:
        pickle.dump(state, handle, protocol=5)


def load_state(path: Path) -> dict:
    # Only reuse snapshots generated by this project's own validation script.
    with path.open("rb") as handle:
        return pickle.load(handle)


def run_steps(model: OfficialBSM1CL) -> None:
    for i in range(len(model.simtime)):
        model.step(i)
    if not np.isfinite(model.ys_eff_all).all():
        raise FloatingPointError("Non-finite effluent state in closed-loop simulation")


def make_dynamic_model(weather: str, official: Path) -> OfficialBSM1CL:
    data = convert_compact_influent(official / "influent_files" / f"{weather}influent.ascii")
    data = with_endpoint(linearize_influent(data, MINUTE))
    # Avoid the upstream final-step simtime/timesteps edge case while retaining
    # every official 15-minute left endpoint through 13.989583 days.
    stop = 14.0 - 2 * MINUTE
    return OfficialBSM1CL(
        data_in=data,
        timestep=MINUTE,
        endtime=stop,
        noise_file=official / "influent_files" / "sensornoise.ascii",
        use_noise=True,
        tempmodel=False,
        activate=False,
    )


def closed_loop_metrics(model: OfficialBSM1CL, start: float = 7.0):
    idx = evaluation_indices(model, start)
    eff = model.ys_eff_all[idx]
    q = eff[:, 14]
    tn, cod, bod5 = model.performance.advanced_quantities(
        eff, components=("totalN", "COD", "BOD5e"),
    ).T
    perf = model.perf_factors_all[idx]
    duration = len(idx) * QUARTER_HOUR
    if not math.isclose(duration, 7.0, abs_tol=1e-6):
        raise AssertionError(f"Evaluation duration is {duration}, expected 7 days")

    metrics = {"flow": float(np.mean(q))}
    for j, name in enumerate(ASM_NAMES[:14]):
        metrics[name] = float(np.sum(eff[:, j] * q) / np.sum(q))
    metrics.update({
        "TN": float(np.sum(tn * q) / np.sum(q)),
        "COD": float(np.sum(cod * q) / np.sum(q)),
        "BOD5": float(np.sum(bod5 * q) / np.sum(q)),
        "EQI": float(np.mean(model.eqi_all[idx])),
        "AE": float(np.mean(perf[:, 1])),
        "PE": float(np.mean(perf[:, 0])),
        "ME": float(np.mean(perf[:, 2])),
        "SNH95": float(np.percentile(eff[:, 9], 95)),
        "TN95": float(np.percentile(tn, 95)),
        "TSS95": float(np.percentile(eff[:, 13], 95)),
        "TN_violation_days": float(np.count_nonzero(tn > 18) * QUARTER_HOUR),
        "SNH_violation_days": float(np.count_nonzero(eff[:, 9] > 4) * QUARTER_HOUR),
        "TSS_violation_days": float(np.count_nonzero(eff[:, 13] > 30) * QUARTER_HOUR),
        "COD_violation_days": float(np.count_nonzero(cod > 100) * QUARTER_HOUR),
        "BOD5_violation_days": float(np.count_nonzero(bod5 > 10) * QUARTER_HOUR),
    })

    # Official perf_plant.m sludge-production inventory balance. The end
    # inventory is the final retained left endpoint, matching start:stop-1.
    volumes = np.array([getattr(model, name).volume for name in REACTORS])
    reactor_series = np.stack([
        getattr(model, f"y_out{j}_all")[idx, 13] for j in range(1, 6)
    ], axis=1)
    reactor_inventory = np.sum(reactor_series * volumes, axis=1) / 1000
    layer_volume = settler_init.DIM[0] * settler_init.DIM[1] / 10
    settler_inventory = np.sum(model.ys_tss_internal_all[idx], axis=1) * layer_volume / 1000
    waste_rate = model.ys_tss_internal_all[idx, -1] * asm_init.QW / 1000
    produced = float(np.sum(waste_rate) * QUARTER_HOUR)
    produced += float(reactor_inventory[-1] + settler_inventory[-1])
    produced -= float(reactor_inventory[0] + settler_inventory[0])
    metrics["SP"] = produced / duration

    klas = model.klas_all[idx]
    scaled_kla = volumes / 1333 * klas
    ae_original = 24 * np.mean(np.sum(
        0.0007 * scaled_kla * klas + 0.3267 * scaled_kla, axis=1,
    ))
    pe_original = 0.04 * np.mean(model.qintr_all[idx] + asm_init.QR + asm_init.QW)
    metrics["AE_original"] = float(ae_original)
    metrics["PE_original"] = float(pe_original)
    metrics["OCI"] = float(5 * metrics["SP"] + metrics["AE"] + metrics["PE"] + metrics["ME"])
    metrics["OCI_original"] = float(
        5 * metrics["SP"] + ae_original + pe_original + metrics["ME"]
    )
    diagnostics = {
        "Qintr_mean": float(np.mean(model.qintr_all[idx])),
        "KLa5_controller_mean": float(np.mean(model.kla5_pid_signal_all[idx])),
        "SNO2_mean_absolute_error": float(np.mean(np.abs(1 - model.y_out2_all[idx, 8]))),
        "SO5_mean_absolute_error": float(np.mean(np.abs(2 - model.y_out5_all[idx, 7]))),
        "SNO2_measured_mean_absolute_error": float(np.mean(np.abs(1 - model.sno2_signal_all[idx]))),
        "SO5_measured_mean_absolute_error": float(np.mean(np.abs(2 - model.so5_signal_all[idx]))),
        "sludge_produced_kg": produced,
        "reactor_inventory_start_kg": float(reactor_inventory[0]),
        "reactor_inventory_end_kg": float(reactor_inventory[-1]),
        "settler_inventory_start_kg": float(settler_inventory[0]),
        "settler_inventory_end_kg": float(settler_inventory[-1]),
    }
    series = {
        "tn": tn, "cod": cod, "bod5": bod5,
        "waste_rate": waste_rate,
        "reactor_inventory": reactor_inventory,
        "settler_inventory": settler_inventory,
    }
    return metrics, diagnostics, idx, series


def export_series(
    path: Path,
    model: OfficialBSM1CL,
    idx: np.ndarray,
    series: dict[str, np.ndarray],
) -> None:
    eff = model.ys_eff_all[idx]
    perf = model.perf_factors_all[idx]
    header = (
        ["time_day"] + ASM_NAMES + [
            "TN", "COD", "BOD5", "EQI", "PE_kWh_d", "AE_kWh_d", "ME_kWh_d",
            "Qintr_m3_d", "KLa5_controller_d^-1", "KLa5_actuator_d^-1",
            "SNO2_measured", "SO5_measured", "noise_SNO2", "noise_SO5",
            "waste_sludge_kg_d", "reactor_TSS_inventory_kg",
            "settler_TSS_inventory_kg", "sludge_height_m",
        ] + [f"settler_TSS_layer_{j}_g_m3" for j in range(1, 11)]
    )
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.writer(handle)
        writer.writerow(header)
        for k, i in enumerate(idx):
            writer.writerow([
                model.simtime[i], *eff[k], series["tn"][k], series["cod"][k],
                series["bod5"][k], model.eqi_all[i], perf[k, 0], perf[k, 1], perf[k, 2],
                model.qintr_all[i], model.kla5_pid_signal_all[i], model.klas_all[i, 4],
                model.sno2_signal_all[i], model.so5_signal_all[i],
                model.noise_sno2_used_all[i], model.noise_so5_used_all[i],
                series["waste_rate"][k], series["reactor_inventory"][k],
                series["settler_inventory"][k], model.sludge_height_all[i],
                *model.ys_tss_internal_all[i],
            ])


def run_warmup(official: Path, days: float, chunk_days: float, out: Path) -> dict:
    """Memory-bounded constant-influent warm-up with seamless state transfer."""
    const = load_official(official / "influent_files" / "constinfluent.ascii")
    chunks = int(math.ceil(days / chunk_days))
    state = None
    final = None
    started = time.perf_counter()
    for chunk in range(chunks):
        this_days = min(chunk_days, days - chunk * chunk_days)
        # Exclude the nominal chunk endpoint: each chunk owns exactly
        # this_days/timestep left endpoints, so adjacent chunks do not repeat it.
        model = OfficialBSM1CL(
            data_in=const, timestep=MINUTE, endtime=this_days - 0.5 * MINUTE, use_noise=False,
        )
        if state is not None:
            model.restore_state(state)
        # Preserve the global time origin for the autonomous ODE solver. Using
        # integer global step indices makes this exactly equal to one long run.
        offset = chunk * chunk_days
        first_step = round(offset / MINUTE)
        last_step = round((offset + this_days) / MINUTE)
        model.simtime = np.arange(first_step, last_step, dtype=float) * MINUTE
        model.data_time = model.data_time + offset
        model.noise_timestep = model.noise_timestep + offset
        run_steps(model)
        state = model.snapshot_state()
        final = model
        print(json.dumps({
            "stage": "constant_warmup", "completed_days": chunk * chunk_days + this_days,
            "total_days": days, "Qintr": model.qintr, "reactor2_SNO": model.y_out2[8],
            "reactor5_SO": model.y_out5[7],
        }), flush=True)
    if final is None or state is None:
        raise ValueError("Warm-up days must be positive")
    summary = {
        "constant_influent_days": days,
        "chunk_days": chunk_days,
        "chunks": chunks,
        "noise": "disabled",
        "runtime_seconds": time.perf_counter() - started,
        "Qintr": float(final.qintr),
        "reactor2_SNO": float(final.y_out2[8]),
        "reactor5_SO": float(final.y_out5[7]),
        "effluent_SNH": float(final.ys_eff[9]),
        "effluent_SNO": float(final.ys_eff[8]),
        "KLa3_KLa4": [float(final.kla3_a), float(final.kla4_a)],
        "SNO2_sensor_max": float(final.sno2_sensor.max_value),
    }
    save_state(out / "constant_warmup_state.pkl", state)
    return {"state": state, "summary": summary}


def initialize_protocol(official: Path, out: Path, warmup_days: float, chunk_days: float) -> dict:
    started = time.perf_counter()
    warmup = run_warmup(official, warmup_days, chunk_days, out)
    print("RUN shared 14-day dry-weather noisy initialization", flush=True)
    dry = make_dynamic_model("dry", official)
    dry.restore_state(warmup["state"])
    run_steps(dry)
    initial_state = dry.snapshot_state()
    save_state(out / "dry_initial_state.pkl", initial_state)
    summary = {
        "protocol": "constant warm-up, then one shared 14-day dry-weather noisy initialization",
        "warmup": warmup["summary"],
        "dry_initialization_days": 14,
        "noise_file_sha256": sha256(official / "influent_files" / "sensornoise.ascii"),
        "noise_columns_one_based": {"SO5": 2, "SNO2": 3},
        "dry_end_Qintr": float(dry.qintr),
        "dry_end_effluent_SNH": float(dry.ys_eff[9]),
        "runtime_seconds": time.perf_counter() - started,
        "snapshot_replay_tests": "test_closed_loop.py; exact trajectory replay required",
    }
    write_json(out / "initialization_summary.json", summary)
    return {"state": initial_state, "summary": summary}


def validate_weather(weather: str, official: Path, out: Path, initial_state: dict) -> dict:
    started = time.perf_counter()
    print(f"RUN dynamic PI {weather}", flush=True)
    model = make_dynamic_model(weather, official)
    model.restore_state(initial_state)
    run_steps(model)
    actual, diagnostics, idx, series = closed_loop_metrics(model, 7.0)
    rows, passed = compare_pi_metrics(actual, PI_DYNAMIC_REF[weather])
    write_comparison(out / f"{weather}_comparison.csv", rows)
    export_series(out / f"{weather}_evaluation_timeseries.csv", model, idx, series)
    summary = {
        "case": f"E03_PI_dynamic_{weather}",
        "status": "PASS_PROVISIONAL" if passed else "FAIL_PROVISIONAL",
        "package_version": md.version("bsm2-python"),
        "integration_step_days": MINUTE,
        "evaluation_step_days": QUARTER_HOUR,
        "evaluation_window_days": [7, 14],
        "evaluation_samples": len(idx),
        "initialization": "constant warm-up and shared 14-day dry initialization (duration in initialization_summary.json)",
        "influent_interpolation": "linear on integration grid (official benchmark.mdl FromWorkspace default)",
        "sensor_noise": "official sensornoise.ascii; SO5 column 2, SNO2 column 3; SNO2 max 20 g N/m3",
        "controller": "project AccumulatingPID; official KLa3=KLa4=240 d^-1",
        "reference": "official Results/closedloop_dyn.pdf",
        "acceptance": ACCEPTANCE,
        "metrics": actual,
        "controller_and_inventory_diagnostics": diagnostics,
        "all_metrics_pass": passed,
        "failed_metrics": [row["metric"] for row in rows if not row["pass"]],
        "runtime_seconds": time.perf_counter() - started,
        "note": "Aggregate project acceptance, not an official full-trajectory equivalence certificate.",
    }
    write_json(out / f"{weather}_summary.json", summary)
    print(json.dumps({
        "case": weather, "status": summary["status"],
        "failed_metrics": summary["failed_metrics"],
        "runtime_seconds": summary["runtime_seconds"],
    }), flush=True)
    return summary


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--case", choices=["dry", "rain", "storm", "all", "initialization"], default="all")
    parser.add_argument("--official-dir", type=Path, default=DEFAULT_OFFICIAL)
    parser.add_argument("--output-dir", type=Path, default=DEFAULT_OUT)
    parser.add_argument("--warmup-days", type=float, default=500.0)
    parser.add_argument("--chunk-days", type=float, default=25.0)
    parser.add_argument(
        "--reuse-initialization", action="store_true",
        help="Reuse this output directory's own dry_initial_state.pkl and initialization_summary.json",
    )
    args = parser.parse_args()
    official = args.official_dir.resolve()
    out = args.output_dir.resolve()
    out.mkdir(parents=True, exist_ok=True)
    if args.warmup_days <= 0 or args.chunk_days <= 0:
        raise ValueError("Warm-up and chunk durations must be positive")
    started = time.perf_counter()

    if args.reuse_initialization:
        initial = {
            "state": load_state(out / "dry_initial_state.pkl"),
            "summary": json.loads((out / "initialization_summary.json").read_text(encoding="utf-8")),
        }
        print("REUSE shared dry initialization generated by this project", flush=True)
    else:
        initial = initialize_protocol(official, out, args.warmup_days, args.chunk_days)

    cases = ["dry", "rain", "storm"] if args.case == "all" else (
        [] if args.case == "initialization" else [args.case]
    )
    summaries = [validate_weather(case, official, out, initial["state"]) for case in cases]
    write_json(out / "run_manifest.json", {
        "cases": summaries,
        "initialization": initial["summary"],
        "requested_warmup_days": args.warmup_days,
        "official_directory": str(official),
        "official_input_sha256": {
            name: sha256(official / "influent_files" / f"{name}influent.ascii")
            for name in ["const", "dry", "rain", "storm"]
        },
        "official_noise_sha256": sha256(official / "influent_files" / "sensornoise.ascii"),
        "package_versions": {
            package: md.version(package) for package in ["bsm2-python", "numpy", "scipy", "numba"]
        },
        "runtime_seconds": time.perf_counter() - started,
        "training_started": False,
    })
    print(json.dumps({"status": "COMPLETE", "cases": [s["status"] for s in summaries]}), flush=True)


if __name__ == "__main__":
    main()
