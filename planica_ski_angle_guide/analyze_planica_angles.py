"""Build a descriptive Planica ski-angle guide from the corrected local data.

This analysis deliberately does not call the resulting values aerodynamic optima.
It identifies a "long-flight reference cohort": the half of the 203 accepted jumps
whose recorded distance is above the value expected from a linear adjustment for
initial speed and the 12 recorded zone-wind variables.  The adjustment is only a
way to reduce obvious environmental imbalance.  Athlete identity, gate, mass,
equipment, and take-off impulse are unavailable, so causal or athlete-specific
recommendations cannot be recovered from this dataset.

Run from the repository root with a Python environment containing NumPy:

    python planica_ski_angle_guide/analyze_planica_angles.py

The compact matrix tuple is:

    V opening / kinematic angle-of-attack proxy / mean absolute roll

All three entries are degrees.  The angle-of-attack proxy is the mean measured ski
pitch minus the trajectory angle.  It is not a true air-relative angle of attack,
because signed vertical wind and a verified tangent-wind sign convention are not
available in the supplied files.
"""

from __future__ import annotations

import csv
import json
from dataclasses import dataclass
from pathlib import Path
from typing import Iterable

import numpy as np


ROOT = Path(__file__).resolve().parents[1]
OUT = Path(__file__).resolve().parent
DATA_DIR = (
    ROOT
    / "simulation"
    / "2024_03_Planica_12_winds"
    / "cleaned"
    / "normalized_corrected"
)
ARCHIVE = DATA_DIR / "combined_dataset.npz"
SAMPLE_INTERVAL_SECONDS = 0.05
MIN_REFERENCE_CELL = 5
BOOTSTRAP_REPLICATES = 2000


@dataclass(frozen=True)
class Phase:
    key: str
    label: str
    start: float
    end: float
    zone: str
    tangent_index: int
    cross_index: int
    turbulence_index: int


PHASES = (
    Phase("early", "Early stabilized flight", 0.15, 0.35, "takeoff", 3, 6, 9),
    Phase("middle", "Middle flight", 0.35, 0.65, "middle", 4, 7, 10),
    Phase("late", "Late flight before landing preparation", 0.65, 0.85, "landing", 5, 8, 11),
)

METRICS = (
    "opening_deg",
    "alpha_kinematic_deg",
    "edge_roll_abs_deg",
    "yaw_half_separation_deg",
    "pitch_left_deg",
    "pitch_right_deg",
    "roll_left_deg",
    "roll_right_deg",
    "yaw_left_deg",
    "yaw_right_deg",
    "roll_asymmetry_deg",
    "yaw_asymmetry_deg",
    "pitch_asymmetry_deg",
    "combined_asymmetry_deg",
    "correction_rate_deg_s",
)


def finite(values: Iterable[float]) -> np.ndarray:
    array = np.asarray(list(values), dtype=float)
    return array[np.isfinite(array)]


def quantiles(values: Iterable[float]) -> tuple[float, float, float]:
    array = finite(values)
    if not len(array):
        return (float("nan"),) * 3
    q25, q50, q75 = np.percentile(array, [25, 50, 75])
    return float(q25), float(q50), float(q75)


def fmt(value: float, digits: int = 2) -> str:
    if not np.isfinite(value):
        return ""
    return f"{value:.{digits}f}"


def csv_distance(raw_filename: str) -> float:
    normalized = DATA_DIR / f"{Path(raw_filename).stem}_cleaned_normalized.csv"
    last_row: dict[str, str] | None = None
    with normalized.open("r", encoding="utf-8-sig", newline="") as handle:
        for last_row in csv.DictReader(handle):
            pass
    if last_row is None:
        raise ValueError(f"No rows in {normalized}")
    return float(last_row["Position"])


def phase_features(
    states: np.ndarray,
    controls: np.ndarray,
    phase: Phase,
) -> dict[str, float]:
    progress = np.arange(len(states), dtype=float) / max(len(states) - 1, 1)
    keep = (progress >= phase.start) & (progress < phase.end)
    if np.count_nonzero(keep) < 3:
        raise ValueError(f"Too few samples for phase {phase.key}")

    x = states[keep]
    u = controls[keep]
    angles = x[:, 7:14]

    opening = angles[:, 0]
    roll_left, roll_right = angles[:, 1], angles[:, 2]
    yaw_left, yaw_right = angles[:, 3], angles[:, 4]
    pitch_left, pitch_right = angles[:, 5], angles[:, 6]
    mean_pitch = (pitch_left + pitch_right) / 2.0
    trajectory_angle = np.degrees(np.arctan2(x[:, 5], x[:, 3]))
    alpha_kinematic = mean_pitch - trajectory_angle

    # The supplied left/right roll and yaw channels use opposite signs.  These
    # summaries preserve the physically useful magnitude while retaining every
    # signed channel separately in the output.
    edge_roll_abs = (np.abs(roll_left) + np.abs(roll_right)) / 2.0
    yaw_half_separation = (yaw_left - yaw_right) / 2.0
    roll_asymmetry = np.abs(roll_left + roll_right)
    yaw_asymmetry = np.abs(yaw_left + yaw_right)
    pitch_asymmetry = np.abs(pitch_left - pitch_right)
    combined_asymmetry = (
        roll_asymmetry + yaw_asymmetry + pitch_asymmetry
    ) / 3.0

    correction_rate = np.median(
        np.abs(np.diff(angles, axis=0) / SAMPLE_INTERVAL_SECONDS)
    )

    return {
        "tangent_m_s": float(np.median(u[:, phase.tangent_index])),
        "crosswind_m_s": float(np.median(u[:, phase.cross_index])),
        "turbulence_m_s": float(np.median(u[:, phase.turbulence_index])),
        "opening_deg": float(np.median(opening)),
        "alpha_kinematic_deg": float(np.median(alpha_kinematic)),
        "edge_roll_abs_deg": float(np.median(edge_roll_abs)),
        "yaw_half_separation_deg": float(np.median(yaw_half_separation)),
        "pitch_left_deg": float(np.median(pitch_left)),
        "pitch_right_deg": float(np.median(pitch_right)),
        "roll_left_deg": float(np.median(roll_left)),
        "roll_right_deg": float(np.median(roll_right)),
        "yaw_left_deg": float(np.median(yaw_left)),
        "yaw_right_deg": float(np.median(yaw_right)),
        "roll_asymmetry_deg": float(np.median(roll_asymmetry)),
        "yaw_asymmetry_deg": float(np.median(yaw_asymmetry)),
        "pitch_asymmetry_deg": float(np.median(pitch_asymmetry)),
        "combined_asymmetry_deg": float(np.median(combined_asymmetry)),
        "correction_rate_deg_s": float(correction_rate),
    }


def write_rows(path: Path, rows: list[dict[str, object]]) -> None:
    if not rows:
        raise ValueError(f"No rows to write to {path}")
    with path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(rows)


def standardized_adjustment(
    distance: np.ndarray,
    initial_speed: np.ndarray,
    wind: np.ndarray,
) -> tuple[np.ndarray, np.ndarray, float]:
    features = np.column_stack((initial_speed, wind))
    means = features.mean(axis=0)
    scales = features.std(axis=0)
    scales[scales == 0] = 1.0
    standardized = (features - means) / scales
    design = np.column_stack((np.ones(len(distance)), standardized))
    coefficients, *_ = np.linalg.lstsq(design, distance, rcond=None)
    predicted = design @ coefficients
    residual = distance - predicted
    total = np.sum((distance - distance.mean()) ** 2)
    r_squared = 1.0 - float(np.sum(residual**2) / total)
    return predicted, residual, r_squared


def bin_label(index: int, low: float, high: float, unit: str) -> str:
    if index == 0:
        return f"low (≤ {low:.2f} {unit})"
    if index == 1:
        return f"middle ({low:.2f}–{high:.2f} {unit})"
    return f"high (> {high:.2f} {unit})"


def bootstrap_difference(
    low: np.ndarray,
    high: np.ndarray,
    rng: np.random.Generator,
) -> tuple[float, float, float]:
    low = finite(low)
    high = finite(high)
    if len(low) < 2 or len(high) < 2:
        return (float("nan"),) * 3
    observed = float(np.median(high) - np.median(low))
    samples = np.empty(BOOTSTRAP_REPLICATES, dtype=float)
    for index in range(BOOTSTRAP_REPLICATES):
        lo = rng.choice(low, size=len(low), replace=True)
        hi = rng.choice(high, size=len(high), replace=True)
        samples[index] = np.median(hi) - np.median(lo)
    lower, upper = np.percentile(samples, [2.5, 97.5])
    return observed, float(lower), float(upper)


def main() -> None:
    archive = np.load(ARCHIVE, allow_pickle=True)
    states = [np.asarray(sequence, dtype=float) for sequence in archive["X"]]
    controls = [np.asarray(sequence, dtype=float) for sequence in archive["U"]]
    filenames = [str(name) for name in archive["filenames"]]
    if not (len(states) == len(controls) == len(filenames) == 203):
        raise ValueError("Expected the corrected 203-jump Planica dataset")

    distances = np.asarray([csv_distance(name) for name in filenames])
    initial_speed = np.asarray([sequence[0, 6] for sequence in states])
    wind = np.asarray(
        [[np.median(control[:, column]) for column in range(12)] for control in controls]
    )
    predicted, residuals, r_squared = standardized_adjustment(
        distances, initial_speed, wind
    )
    residual_cutoff = float(np.median(residuals))
    reference = residuals >= residual_cutoff

    jump_rows: list[dict[str, object]] = []
    for jump_index, (name, x, u) in enumerate(zip(filenames, states, controls)):
        for phase in PHASES:
            values = phase_features(x, u, phase)
            jump_rows.append(
                {
                    "jump_index": jump_index,
                    "filename": name,
                    "phase": phase.key,
                    "phase_label": phase.label,
                    "zone": phase.zone,
                    "distance_m": distances[jump_index],
                    "initial_speed_m_s": initial_speed[jump_index],
                    "expected_distance_m": predicted[jump_index],
                    "distance_residual_m": residuals[jump_index],
                    "long_flight_reference": int(reference[jump_index]),
                    **values,
                }
            )
    write_rows(OUT / "jump_phase_features.csv", jump_rows)

    rows_by_phase = {
        phase.key: [row for row in jump_rows if row["phase"] == phase.key]
        for phase in PHASES
    }

    matrix_rows: list[dict[str, object]] = []
    phase_rows: list[dict[str, object]] = []
    crosswind_rows: list[dict[str, object]] = []
    effect_rows: list[dict[str, object]] = []
    bin_summary: dict[str, dict[str, list[float]]] = {}
    rng = np.random.default_rng(20261203)

    for phase in PHASES:
        phase_data = rows_by_phase[phase.key]
        tangent = np.asarray([float(row["tangent_m_s"]) for row in phase_data])
        turbulence = np.asarray([float(row["turbulence_m_s"]) for row in phase_data])
        crosswind = np.asarray([float(row["crosswind_m_s"]) for row in phase_data])
        tangent_breaks = np.quantile(tangent, [1 / 3, 2 / 3])
        turbulence_breaks = np.quantile(turbulence, [1 / 3, 2 / 3])
        crosswind_breaks = np.quantile(crosswind, [1 / 3, 2 / 3])
        tangent_bins = np.digitize(tangent, tangent_breaks)
        turbulence_bins = np.digitize(turbulence, turbulence_breaks)
        crosswind_bins = np.digitize(crosswind, crosswind_breaks)
        bin_summary[phase.key] = {
            "tangent_m_s": tangent_breaks.tolist(),
            "turbulence_m_s": turbulence_breaks.tolist(),
            "crosswind_m_s": crosswind_breaks.tolist(),
        }

        phase_reference = [row for row in phase_data if row["long_flight_reference"]]
        phase_record: dict[str, object] = {
            "phase": phase.key,
            "phase_label": phase.label,
            "zone": phase.zone,
            "phase_start_fraction": phase.start,
            "phase_end_fraction": phase.end,
            "all_n": len(phase_data),
            "reference_n": len(phase_reference),
        }
        for metric in METRICS:
            q25, median, q75 = quantiles(float(row[metric]) for row in phase_reference)
            phase_record[f"{metric}_q25"] = q25
            phase_record[f"{metric}_median"] = median
            phase_record[f"{metric}_q75"] = q75
        phase_rows.append(phase_record)

        for turbulence_bin in range(3):
            for tangent_bin in range(3):
                all_indices = np.flatnonzero(
                    (turbulence_bins == turbulence_bin)
                    & (tangent_bins == tangent_bin)
                )
                reference_indices = np.asarray(
                    [index for index in all_indices if phase_data[index]["long_flight_reference"]],
                    dtype=int,
                )
                sufficient = len(reference_indices) >= MIN_REFERENCE_CELL
                row: dict[str, object] = {
                    "phase": phase.key,
                    "phase_label": phase.label,
                    "zone": phase.zone,
                    "phase_start_fraction": phase.start,
                    "phase_end_fraction": phase.end,
                    "tangent_bin": tangent_bin,
                    "tangent_label": bin_label(
                        tangent_bin, *tangent_breaks, "m/s"
                    ),
                    "turbulence_bin": turbulence_bin,
                    "turbulence_label": bin_label(
                        turbulence_bin, *turbulence_breaks, "m/s"
                    ),
                    "all_n": len(all_indices),
                    "reference_n": len(reference_indices),
                    "status": "descriptive" if sufficient else "insufficient (<5 reference jumps)",
                }
                for metric in METRICS:
                    values = [float(phase_data[index][metric]) for index in reference_indices]
                    q25, median, q75 = quantiles(values)
                    row[f"{metric}_q25"] = q25
                    row[f"{metric}_median"] = median
                    row[f"{metric}_q75"] = q75
                if sufficient:
                    row["compact_tuple_V_alpha_edge_deg"] = (
                        f"{row['opening_deg_median']:.1f} / "
                        f"{row['alpha_kinematic_deg_median']:.1f} / "
                        f"{row['edge_roll_abs_deg_median']:.1f}"
                    )
                else:
                    row["compact_tuple_V_alpha_edge_deg"] = ""
                matrix_rows.append(row)

        for cross_bin in range(3):
            indices = np.flatnonzero(crosswind_bins == cross_bin)
            record: dict[str, object] = {
                "phase": phase.key,
                "phase_label": phase.label,
                "zone": phase.zone,
                "crosswind_bin": cross_bin,
                "crosswind_label": bin_label(
                    cross_bin, *crosswind_breaks, "m/s"
                ),
                "n": len(indices),
            }
            for metric in (
                "combined_asymmetry_deg",
                "roll_asymmetry_deg",
                "yaw_asymmetry_deg",
                "pitch_asymmetry_deg",
                "correction_rate_deg_s",
            ):
                q25, median, q75 = quantiles(
                    float(phase_data[index][metric]) for index in indices
                )
                record[f"{metric}_q25"] = q25
                record[f"{metric}_median"] = median
                record[f"{metric}_q75"] = q75
            crosswind_rows.append(record)

        reference_mask = np.asarray(
            [bool(row["long_flight_reference"]) for row in phase_data]
        )
        driver_definitions = {
            "tangent_m_s": (tangent, tangent_bins),
            "turbulence_m_s": (turbulence, turbulence_bins),
            "crosswind_m_s": (crosswind, crosswind_bins),
        }
        for driver, (driver_values, driver_bins) in driver_definitions.items():
            low_indices = np.flatnonzero(reference_mask & (driver_bins == 0))
            high_indices = np.flatnonzero(reference_mask & (driver_bins == 2))
            for metric in (
                "opening_deg",
                "alpha_kinematic_deg",
                "edge_roll_abs_deg",
                "combined_asymmetry_deg",
                "correction_rate_deg_s",
            ):
                low = np.asarray([float(phase_data[index][metric]) for index in low_indices])
                high = np.asarray([float(phase_data[index][metric]) for index in high_indices])
                difference, ci_low, ci_high = bootstrap_difference(low, high, rng)
                if np.isfinite(ci_low) and ci_low > 0:
                    direction = "higher in high bin"
                elif np.isfinite(ci_high) and ci_high < 0:
                    direction = "lower in high bin"
                else:
                    direction = "uncertain"
                effect_rows.append(
                    {
                        "phase": phase.key,
                        "phase_label": phase.label,
                        "driver": driver,
                        "outcome": metric,
                        "low_n": len(low),
                        "high_n": len(high),
                        "high_minus_low_median": difference,
                        "bootstrap_95_ci_low": ci_low,
                        "bootstrap_95_ci_high": ci_high,
                        "descriptive_direction": direction,
                    }
                )

    write_rows(OUT / "phase_reference.csv", phase_rows)
    write_rows(OUT / "wind_angle_matrix.csv", matrix_rows)
    write_rows(OUT / "crosswind_stability.csv", crosswind_rows)
    write_rows(OUT / "wind_effects.csv", effect_rows)

    matrix_lookup = {
        (row["phase"], row["turbulence_bin"], row["tangent_bin"]): row
        for row in matrix_rows
    }
    markdown = [
        "# Planica descriptive ski-angle matrix",
        "",
        "Cell tuple: **V opening / kinematic AoA proxy / mean absolute roll**, in degrees. ",
        "`n` is the number of long-flight reference jumps in the cell. A dash means fewer than five reference jumps.",
        "The wind bins are phase- and zone-specific Planica terciles, not universal thresholds.",
        "",
    ]
    for phase in PHASES:
        tangent_breaks = bin_summary[phase.key]["tangent_m_s"]
        turbulence_breaks = bin_summary[phase.key]["turbulence_m_s"]
        markdown.extend(
            [
                f"## {phase.label}",
                "",
                f"Uses the **{phase.zone}** wind zone and {phase.start:.0%}–{phase.end:.0%} of recorded flight time.",
                "",
                "| Turbulence \\ tangent | "
                + " | ".join(bin_label(i, *tangent_breaks, "m/s") for i in range(3))
                + " |",
                "|---|---:|---:|---:|",
            ]
        )
        for turbulence_bin in range(3):
            cells = []
            for tangent_bin in range(3):
                row = matrix_lookup[(phase.key, turbulence_bin, tangent_bin)]
                value = row["compact_tuple_V_alpha_edge_deg"] or "—"
                cells.append(f"{value} (n={row['reference_n']})")
            markdown.append(
                "| "
                + bin_label(turbulence_bin, *turbulence_breaks, "m/s")
                + " | "
                + " | ".join(cells)
                + " |"
            )
        markdown.append("")
    (OUT / "matrix_guide.md").write_text("\n".join(markdown) + "\n", encoding="utf-8")

    summary = {
        "accepted_jumps": len(filenames),
        "distance_m": {
            "min": float(distances.min()),
            "median": float(np.median(distances)),
            "max": float(distances.max()),
        },
        "long_flight_reference": {
            "definition": "upper half of distance residual after OLS adjustment for initial speed and 12 zone-wind medians",
            "n": int(reference.sum()),
            "residual_cutoff_m": residual_cutoff,
            "adjustment_r_squared": r_squared,
        },
        "phase_definitions": [phase.__dict__ for phase in PHASES],
        "wind_tercile_breaks": bin_summary,
        "minimum_reference_cell": MIN_REFERENCE_CELL,
        "compact_tuple": "V opening / kinematic AoA proxy / mean absolute roll (degrees)",
        "limitations": [
            "observational single-event Planica data; not a causal optimization",
            "athlete identity, gate, mass, equipment, and take-off impulse are unavailable",
            "kinematic AoA is ski pitch minus trajectory angle, not a fully air-relative AoA",
            "crosswind is unsigned in the supplied data, so left/right corrections cannot be inferred",
            "project angle frames have not been independently calibrated against the literature frames",
        ],
    }
    (OUT / "analysis_summary.json").write_text(
        json.dumps(summary, indent=2) + "\n", encoding="utf-8"
    )

    print(f"Wrote Planica angle-guide outputs to {OUT}")
    print(
        f"Accepted jumps: {len(filenames)}; reference jumps: {int(reference.sum())}; "
        f"adjustment R^2={r_squared:.3f}"
    )


if __name__ == "__main__":
    main()
