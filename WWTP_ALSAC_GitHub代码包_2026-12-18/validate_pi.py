"""Validate the default BSM1 PI closed loop under constant influent.

The upstream BSM1CL docstring says "Not validated yet". This script therefore
reports a project-level provisional comparison against official closed-loop
steady-state results; it does not claim upstream validation or dynamic PI
acceptance. Dynamic weather evaluation is a separate gate.
"""
from __future__ import annotations

import argparse
import csv
import importlib.metadata as md
import json
import math
import time
from pathlib import Path

import numpy as np
from bsm2_python.bsm1_cl import BSM1CL
from bsm2_python.bsm2.init import aerationcontrolinit_bsm1 as ac_init
from bsm2_python.bsm2.init import asm1init_bsm1 as asm_init

from controllers import AccumulatingPID
from validate_bsm1 import (
    ASM_NAMES, DEFAULT_OFFICIAL, MINUTE, load_official, sha256, write_json,
)

ROOT = Path(__file__).resolve().parent
EFFLUENT_REF = np.array([
    30, 0.80801, 4.39, 0.16993, 9.7905, 0.58893, 1.7295, 2.0,
    13.5243, 0.67193, 0.6645, 0.012455, 3.8277, 12.5016,
    18061, 15, 0, 0, 0, 0, 0,
])
TSS_REF = np.array([
    12.5016, 18.1183, 29.548, 69.0015, 356.2825,
    356.2825, 356.2825, 356.2825, 356.2825, 6399.2982,
])
RTOL = 0.002
ATOL = 0.001


def compare(name: str, actual: float, reference: float) -> dict:
    return {
        "metric": name, "actual": float(actual), "reference": float(reference),
        "abs_error": float(actual - reference),
        "rel_error": float((actual - reference) / reference) if reference else None,
        "rtol": RTOL, "atol": ATOL,
        "pass": math.isclose(float(actual), float(reference), rel_tol=RTOL, abs_tol=ATOL),
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--official-dir", type=Path, default=DEFAULT_OFFICIAL)
    parser.add_argument("--output-dir", type=Path, default=ROOT / "pi_validation_results")
    parser.add_argument("--endtime", type=float, default=200.0)
    parser.add_argument("--controller", choices=["upstream", "accumulating"], default="upstream")
    parser.add_argument("--official-fixed-klas", action="store_true",
                        help="Use official BSM1 KLa3=KLa4=240 instead of upstream BSM2-derived values")
    args = parser.parse_args()
    official = args.official_dir.resolve()
    out = args.output_dir.resolve()
    out.mkdir(parents=True, exist_ok=True)
    started = time.perf_counter()

    data = load_official(official / "influent_files" / "constinfluent.ascii")
    model = BSM1CL(
        data_in=data, timestep=MINUTE, endtime=args.endtime,
        use_noise=0, tempmodel=False, activate=False,
    )
    if args.controller == "accumulating":
        model.qintr_pid = AccumulatingPID(**ac_init.PID_QINTR_PARAMS)
        model.kla5_pid = AccumulatingPID(**ac_init.PID_KLA5_PARAMS)
    if args.official_fixed_klas:
        model.kla3_a = float(asm_init.KLA3)
        model.kla4_a = float(asm_init.KLA4)
    tail_start = max(0, len(model.simtime) - 1440)
    tail = []
    for i in range(len(model.simtime)):
        model.step(i)
        if i >= tail_start:
            tail.append([
                model.simtime[i], model.qintr, *model.klas,
                model.sno2_signal, model.so5_signal, *model.ys_eff,
            ])
    if not np.isfinite(model.ys_eff_all).all():
        raise FloatingPointError("Non-finite effluent state in PI simulation")

    rows = [compare(f"effluent_{n}", a, r) for n, a, r in zip(ASM_NAMES, model.ys_eff, EFFLUENT_REF)]
    rows += [compare(f"settler_TSS_layer_{j + 1}", a, r) for j, (a, r) in enumerate(zip(model.ys_tss_internal, TSS_REF))]
    rows += [
        compare("internal_recycle_Qintr", model.qintr, 16485.6075),
        compare("reactor2_SNO", model.y_out2[8], 1.0),
        compare("reactor5_SO", model.y_out5[7], 2.0),
    ]
    passed = all(row["pass"] for row in rows)
    with (out / "pi_steady_comparison.csv").open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)

    tail_array = np.asarray(tail)
    header = ["time_day", "Qintr", "KLa1", "KLa2", "KLa3", "KLa4", "KLa5", "SNO2_measured", "SO5_measured"] + [
        f"effluent_{name}" for name in ASM_NAMES
    ]
    with (out / "pi_steady_last_day.csv").open("w", newline="", encoding="utf-8") as f:
        writer = csv.writer(f)
        writer.writerow(header)
        writer.writerows(tail_array)

    stability = {
        "Qintr_last_day_range": float(np.ptp(tail_array[:, 1])),
        "KLa5_last_day_range": float(np.ptp(tail_array[:, 6])),
        "SNO2_measured_last_day_range": float(np.ptp(tail_array[:, 7])),
        "SO5_measured_last_day_range": float(np.ptp(tail_array[:, 8])),
        "effluent_SNH_last_day_range": float(np.ptp(tail_array[:, 9 + 9])),
        "effluent_SNO_last_day_range": float(np.ptp(tail_array[:, 9 + 8])),
    }
    summary = {
        "case": f"E03_PI_constant_influent_steady_{args.controller}",
        "status": "PASS_PROVISIONAL" if passed else "FAIL_PROVISIONAL",
        "controller_implementation": args.controller,
        "official_fixed_KLa3_KLa4": args.official_fixed_klas,
        "fixed_KLa3_KLa4_per_day": [float(model.kla3_a), float(model.kla4_a)],
        "package_version": md.version("bsm2-python"),
        "upstream_warning": "BSM1CL docstring: Not validated yet; use at your own risk",
        "integration_step_days": MINUTE, "endtime_days": args.endtime,
        "noise": "disabled for ideal-sensor steady-state comparison",
        "runtime_seconds": time.perf_counter() - started,
        "reference": "official Results/closedloop_ss.pdf",
        "acceptance": f"project provisional due to rounded reference values: rtol={RTOL}, atol={ATOL}",
        "all_reference_checks_pass": passed,
        "effluent": dict(zip(ASM_NAMES, map(float, model.ys_eff))),
        "settler_tss": list(map(float, model.ys_tss_internal)),
        "Qintr": float(model.qintr), "reactor2_SNO": float(model.y_out2[8]),
        "reactor5_SO": float(model.y_out5[7]),
        "last_day_stability": stability,
        "remaining_gate": "Dynamic dry/rain/storm PI performance with official sensor noise has not been accepted by this run.",
        "official_const_input_sha256": sha256(official / "influent_files" / "constinfluent.ascii"),
    }
    write_json(out / "pi_steady_summary.json", summary)
    print(json.dumps({"status": summary["status"], "runtime_seconds": summary["runtime_seconds"],
                      "Qintr": summary["Qintr"], "reactor2_SNO": summary["reactor2_SNO"],
                      "reactor5_SO": summary["reactor5_SO"], "failed_metrics": [r["metric"] for r in rows if not r["pass"]]},
                     indent=2))


if __name__ == "__main__":
    main()
