"""Build a distance-resolved, wind-vector-aware Planica angle guide.

This is an engineering prior, not an athlete prescription.  The calm reference
curve comes from the long-flight half of the 203 accepted Planica sensor jumps.
Published wind studies supply directional rules and bounds; they do not publish
a universal degree-per-m/s optimum.  Therefore this script keeps three things
separate:

1. the observed Planica reference curve every 5 m;
2. exact relative-airflow geometry for a specified wind vector; and
3. an explicitly labelled interpolation prior for the unknown optimal AoA shift.

Positive longitudinal wind means headwind, matching the convention used in the
Jung et al. optimisation papers and the FIS result sheets.  The wind is resolved
along the local Planica landing-hill tangent.  Positive updraft is vertically
upward; crosswind is a magnitude because the local archive has no side sign.

Run from the repository root with NumPy available, for example:

    $env:PYTHONPATH = (Resolve-Path '.video_tools').Path
    python planica_ski_angle_guide/build_distance_wind_guide.py
"""

from __future__ import annotations

import csv
import json
import math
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
REFERENCE_FEATURES = OUT / "jump_phase_features.csv"
HILL_PROFILE = ROOT / "simulation_website" / "public" / "data" / "hill-profile.json"

DISTANCES_M = np.arange(0.0, 240.0 + 0.1, 5.0)
LONGITUDINAL_M_S = np.arange(-2.0, 2.0 + 0.01, 0.25)
READABLE_WINDS_M_S = (-1.0, -0.5, 0.0, 0.5, 1.0)
VECTOR_OFFSETS_DEG = (-20.0, 0.0, 20.0)
UPDRAFTS_M_S = (-1.0, 0.0, 1.0)
CROSSWINDS_M_S = (0.0, 1.5, 3.0)
TURBULENCE_M_S = (0.10, 0.30, 0.50)

# Jung et al. (2019) reported that the maximum optimum-alpha difference on the
# simulated flying hill was 4.9 deg over wind scenarios spanning -4 to +4 m/s.
# The paper did not publish a transferable linear response.  The 1 deg/(m/s)
# centre below is therefore an engineering interpolation, deliberately smaller
# than the published maximum envelope of 4.9/4 = 1.225 deg/(m/s).
ENGINEERING_ALPHA_SLOPE_DEG_PER_M_S = 1.0
PUBLISHED_MAX_ALPHA_SHIFT_DEG = 4.9
PUBLISHED_ENVELOPE_SLOPE_DEG_PER_M_S = 4.9 / 4.0


def write_rows(path: Path, rows: list[dict[str, object]]) -> None:
    if not rows:
        raise ValueError(f"No rows to write to {path}")
    with path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(rows)


def q(values: Iterable[float], percentile: float) -> float:
    array = np.asarray(list(values), dtype=float)
    array = array[np.isfinite(array)]
    return float(np.percentile(array, percentile)) if len(array) else float("nan")


def fmt(value: float, digits: int = 1) -> str:
    return "" if not np.isfinite(value) else f"{value:.{digits}f}"


def normalized_csv(raw_filename: str) -> Path:
    return DATA_DIR / f"{Path(raw_filename).stem}_cleaned_normalized.csv"


def load_reference_filenames() -> set[str]:
    with REFERENCE_FEATURES.open("r", encoding="utf-8-sig", newline="") as handle:
        rows = list(csv.DictReader(handle))
    return {row["filename"] for row in rows if row["long_flight_reference"] == "1"}


def load_reference_jumps() -> list[tuple[np.ndarray, np.ndarray]]:
    archive = np.load(ARCHIVE, allow_pickle=True)
    reference = load_reference_filenames()
    jumps: list[tuple[np.ndarray, np.ndarray]] = []

    for index, filename_value in enumerate(archive["filenames"]):
        filename = str(filename_value)
        if filename not in reference:
            continue
        with normalized_csv(filename).open(
            "r", encoding="utf-8-sig", newline=""
        ) as handle:
            rows = list(csv.DictReader(handle))
        position = np.asarray([float(row["Position"]) for row in rows], dtype=float)
        states = np.asarray(archive["X"][index], dtype=float)
        if len(position) != len(states):
            raise ValueError(f"CSV/state length mismatch for {filename}")
        order = np.argsort(position)
        position = position[order]
        states = states[order]
        unique = np.r_[True, np.diff(position) > 1e-9]
        jumps.append((position[unique], states[unique]))
    return jumps


def load_hill_profile() -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    payload = json.loads(HILL_PROFILE.read_text(encoding="utf-8"))
    points = np.asarray(payload["points"], dtype=float)
    x = points[:, 0]
    z = points[:, 1]
    distance = np.sqrt(x**2 + z**2)
    slope = np.degrees(np.arctan(np.gradient(z, x)))
    order = np.argsort(distance)
    return distance[order], x[order], slope[order]


def interpolate(position: np.ndarray, values: np.ndarray, distance: float) -> float:
    return float(np.interp(distance, position, values))


def distance_reference_rows() -> list[dict[str, object]]:
    jumps = load_reference_jumps()
    hill_distance, hill_x, hill_slope = load_hill_profile()
    rows: list[dict[str, object]] = []

    for distance in DISTANCES_M:
        samples: list[dict[str, float]] = []
        for position, state in jumps:
            if distance < position[0] - 1e-6 or distance > position[-1] + 1e-6:
                continue
            vx = interpolate(position, state[:, 3], distance)
            vz = interpolate(position, state[:, 5], distance)
            mean_pitch = interpolate(position, (state[:, 12] + state[:, 13]) / 2.0, distance)
            trajectory = math.degrees(math.atan2(vz, vx))
            samples.append(
                {
                    "v_opening": interpolate(position, state[:, 7], distance),
                    "alpha": mean_pitch - trajectory,
                    "pitch": mean_pitch,
                    "trajectory": trajectory,
                    "edge": interpolate(
                        position,
                        (np.abs(state[:, 8]) + np.abs(state[:, 9])) / 2.0,
                        distance,
                    ),
                    "yaw_half": interpolate(
                        position,
                        np.abs(state[:, 10] - state[:, 11]) / 2.0,
                        distance,
                    ),
                    "speed": interpolate(position, state[:, 6], distance),
                    "vx": vx,
                    "vz": vz,
                }
            )

        if not samples:
            continue
        n = len(samples)
        confidence = (
            "reference"
            if n >= 80
            else "survivor-biased"
            if n >= 20
            else "very-low-n"
        )
        row: dict[str, object] = {
            "distance_m": int(distance),
            "n_reference_jumps": n,
            "coverage_status": confidence,
            "hill_x_m": round(float(np.interp(distance, hill_distance, hill_x)), 3),
            "hill_tangent_deg": round(
                float(np.interp(distance, hill_distance, hill_slope)), 3
            ),
        }
        for key in (
            "v_opening",
            "alpha",
            "pitch",
            "trajectory",
            "edge",
            "yaw_half",
            "speed",
            "vx",
            "vz",
        ):
            values = [sample[key] for sample in samples]
            row[f"{key}_q25_deg" if key not in ("speed", "vx", "vz") else f"{key}_q25_m_s"] = round(q(values, 25), 3)
            row[f"{key}_median_deg" if key not in ("speed", "vx", "vz") else f"{key}_median_m_s"] = round(q(values, 50), 3)
            row[f"{key}_q75_deg" if key not in ("speed", "vx", "vz") else f"{key}_q75_m_s"] = round(q(values, 75), 3)
        rows.append(row)
    return rows


def beta_safe_band(distance: float) -> tuple[float, float]:
    # Literature-supported anchor: about 10 deg is a robust whole-system value,
    # and the optimiser pushes beta to the athlete-specific minimum for most of
    # the flight.  The distance-dependent widening is an operational envelope,
    # not a measured Planica optimum.
    anchors = np.asarray([0, 15, 30, 170, 190, 210, 230, 240], dtype=float)
    lows = np.asarray([15, 10, 5, 5, 8, 14, 22, 28], dtype=float)
    highs = np.asarray([25, 18, 12, 12, 16, 24, 34, 40], dtype=float)
    return (
        float(np.interp(distance, anchors, lows)),
        float(np.interp(distance, anchors, highs)),
    )


def hip_safe_band(distance: float) -> tuple[float, float]:
    anchors = np.asarray([0, 25, 160, 190, 210, 240], dtype=float)
    lows = np.asarray([155, 165, 165, 170, 165, 150], dtype=float)
    highs = np.asarray([175, 175, 175, 180, 180, 175], dtype=float)
    return (
        float(np.interp(distance, anchors, lows)),
        float(np.interp(distance, anchors, highs)),
    )


def evidence_grade(distance: float, n: int, turbulence: float) -> str:
    if distance < 30:
        return "D-transition/early-wind-effect-is-athlete-specific"
    if distance > 200 or n < 20:
        return "D-survivor-bias-or-low-n"
    if turbulence > 0.30:
        return "D-no-fixed-angle-in-gusts"
    if turbulence > 0.15:
        return "C-engineering-prior-with-stability-margin"
    return "C-model-informed-engineering-prior"


def wind_solution(
    reference: dict[str, object],
    headwind: float,
    direction_offset: float = 0.0,
    updraft: float = 0.0,
    crosswind: float = 0.0,
    turbulence: float = 0.10,
) -> dict[str, object]:
    distance = float(reference["distance_m"])
    alpha_reference = float(reference["alpha_median_deg"])
    vx = float(reference["vx_median_m_s"])
    vz = float(reference["vz_median_m_s"])
    hill_angle = float(reference["hill_tangent_deg"])

    # A positive h is a wind vector opposite the downhill hill tangent.  The
    # direction offset is applied within the vertical plane.  Crosswind is a
    # magnitude only, reflecting the missing side sign in the local archive.
    wind_axis = math.radians(hill_angle + direction_offset)
    wind_x = -headwind * math.cos(wind_axis)
    wind_z = -headwind * math.sin(wind_axis) + updraft
    rel_x = vx - wind_x
    rel_y = -crosswind
    rel_z = vz - wind_z
    relative_speed = math.sqrt(rel_x**2 + rel_y**2 + rel_z**2)
    relative_path = math.degrees(math.atan2(rel_z, math.hypot(rel_x, rel_y)))
    crossflow = math.degrees(math.atan2(abs(rel_y), abs(rel_x)))

    centre_shift = float(
        np.clip(
            -ENGINEERING_ALPHA_SLOPE_DEG_PER_M_S * headwind,
            -PUBLISHED_MAX_ALPHA_SHIFT_DEG,
            PUBLISHED_MAX_ALPHA_SHIFT_DEG,
        )
    )
    envelope = min(
        PUBLISHED_MAX_ALPHA_SHIFT_DEG,
        PUBLISHED_ENVELOPE_SLOPE_DEG_PER_M_S * abs(headwind),
    )
    if headwind > 0:
        alpha_low, alpha_high = alpha_reference - envelope, alpha_reference
    elif headwind < 0:
        alpha_low, alpha_high = alpha_reference, alpha_reference + envelope
    else:
        alpha_low = alpha_high = alpha_reference
    alpha_centre = alpha_reference + centre_shift
    ground_pitch = alpha_centre + relative_path
    beta_low, beta_high = beta_safe_band(distance)
    hip_low, hip_high = hip_safe_band(distance)

    if turbulence <= 0.15:
        stability_mode = "steady-performance-prior"
    elif turbulence <= 0.30:
        stability_mode = "use-safe-centre-not-aggressive-bound"
    else:
        stability_mode = "no-fixed-optimum-preserve-symmetry-and-margin"

    if crosswind < 3.0:
        crosswind_action = "keep-left-right-symmetric"
    elif crosswind < 4.5:
        crosswind_action = "symmetry-priority-monitor-yaw-roll"
    else:
        crosswind_action = "outside-normal-guide-stability-hazard"

    return {
        "distance_m": int(distance),
        "n_reference_jumps": int(reference["n_reference_jumps"]),
        "coverage_status": reference["coverage_status"],
        "headwind_m_s_positive_is_headwind": round(headwind, 2),
        "wind_direction_offset_from_hill_tangent_deg": round(direction_offset, 1),
        "updraft_m_s_positive_is_up": round(updraft, 2),
        "crosswind_magnitude_m_s": round(crosswind, 2),
        "turbulence_or_gust_scale_m_s": round(turbulence, 2),
        "hill_tangent_deg": round(hill_angle, 2),
        "reference_alpha_air_deg": round(alpha_reference, 2),
        "alpha_engineering_centre_deg": round(alpha_centre, 2),
        "alpha_directional_low_deg": round(alpha_low, 2),
        "alpha_directional_high_deg": round(alpha_high, 2),
        "alpha_centre_shift_deg": round(centre_shift, 2),
        "ground_referenced_ski_pitch_centre_deg": round(ground_pitch, 2),
        "relative_airflow_path_deg": round(relative_path, 2),
        "relative_air_speed_m_s": round(relative_speed, 2),
        "crossflow_angle_deg": round(crossflow, 2),
        "v_opening_reference_deg": round(float(reference["v_opening_median_deg"]), 2),
        "v_opening_q25_deg": round(float(reference["v_opening_q25_deg"]), 2),
        "v_opening_q75_deg": round(float(reference["v_opening_q75_deg"]), 2),
        "body_to_ski_safe_low_deg": round(beta_low, 1),
        "body_to_ski_safe_high_deg": round(beta_high, 1),
        "hip_angle_safe_low_deg": round(hip_low, 1),
        "hip_angle_safe_high_deg": round(hip_high, 1),
        "project_edge_roll_reference_deg_not_target": round(
            float(reference["edge_median_deg"]), 2
        ),
        "isolated_ski_edge_aero_range_deg_not_sensor_equivalent": "5-10",
        "stability_mode": stability_mode,
        "crosswind_action": crosswind_action,
        "early_reverse_wind_effect_warning": (
            "yes-aerodynamic-polar-dependent" if distance <= 35 else "no"
        ),
        "evidence_grade": evidence_grade(
            distance, int(reference["n_reference_jumps"]), turbulence
        ),
    }


def longitudinal_rows(reference_rows: list[dict[str, object]]) -> list[dict[str, object]]:
    return [
        wind_solution(reference, float(wind))
        for reference in reference_rows
        for wind in LONGITUDINAL_M_S
    ]


def vector_sensitivity_rows(
    reference_rows: list[dict[str, object]],
) -> list[dict[str, object]]:
    selected = [row for row in reference_rows if int(row["distance_m"]) % 10 == 0]
    return [
        wind_solution(
            reference,
            headwind,
            direction_offset,
            updraft,
            crosswind,
            turbulence,
        )
        for reference in selected
        for headwind in (-1.0, 0.0, 1.0)
        for direction_offset in VECTOR_OFFSETS_DEG
        for updraft in UPDRAFTS_M_S
        for crosswind in CROSSWINDS_M_S
        for turbulence in TURBULENCE_M_S
    ]


def readable_guide(reference_rows: list[dict[str, object]]) -> str:
    selected = {
        int(row["distance_m"]): row
        for row in reference_rows
        if int(row["distance_m"]) % 10 == 0
        and 10 <= int(row["distance_m"]) <= 220
    }
    lines = [
        "# Planica 10 m wind-angle lookup",
        "",
        "This is the readable slice of the full 5 m guide. Positive wind is headwind; negative is tailwind. "
        "Each cell is **air-relative AoA engineering centre / ground-referenced ski pitch / V opening / body-to-ski safe band**, in degrees. "
        "It assumes wind along the local hill tangent, zero independent updraft, zero crosswind, and low turbulence.",
        "",
        "The AoA centre uses an explicitly provisional 1.0° per 1 m/s interpolation inside the published flying-hill bound (maximum reported optimum adjustment 4.9°). "
        "It is not a measured universal response. Use `distance_longitudinal_guide.csv` for the directional AoA band and evidence flags.",
        "",
        "| Distance | −1.0 m/s | −0.5 m/s | 0.0 m/s | +0.5 m/s | +1.0 m/s | n |",
        "|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for distance, reference in selected.items():
        cells = []
        for wind in READABLE_WINDS_M_S:
            result = wind_solution(reference, wind)
            cells.append(
                f"{result['alpha_engineering_centre_deg']:.1f} / "
                f"{result['ground_referenced_ski_pitch_centre_deg']:.1f} / "
                f"{result['v_opening_reference_deg']:.1f} / "
                f"{result['body_to_ski_safe_low_deg']:.0f}–{result['body_to_ski_safe_high_deg']:.0f}"
            )
        lines.append(
            f"| {distance} m | " + " | ".join(cells) + f" | {reference['n_reference_jumps']} |"
        )

    lines.extend(
        [
            "",
            "## Non-negotiable interpretation rules",
            "",
            "- **0–35 m:** the cell is a comparison prior, not a coaching command. Published models show that local early headwind can help or hurt depending on the athlete's drag/lift polar; a universal sign does not exist there.",
            "- **After 200 m:** the local reference becomes survivor-biased because only jumps that reached the distance remain. At 220 m only part of the 102-jump reference cohort is still represented.",
            "- **Crosswind below 3 m/s:** do not manufacture a left/right ski asymmetry. The research-supported default is symmetry; use the computed crossflow angle as a disturbance indicator.",
            "- **Gust scale above 0.30 m/s:** the fixed centre should not be treated as an optimum. Use the athlete's safe central posture and preserve pitching margin.",
            "- **Roll/edge:** the project sensor roll is shown in the CSV as a reference only. It is not interchangeable with the 5–10° isolated-ski edge range from wind-tunnel work.",
        ]
    )
    return "\n".join(lines) + "\n"


def wind_range_rows() -> list[dict[str, object]]:
    return [
        {
            "source": "FIS Planica 2025 final competition",
            "scope": "round 1 displayed average longitudinal wind",
            "min_m_s": -0.13,
            "max_m_s": 0.32,
            "average_m_s": 0.11,
            "interpretation": "positive=headwind; common broadcast range",
            "url": "https://medias3.fis-ski.com/pdf/2025/JP/3190/2025JP3190RL.pdf",
        },
        {
            "source": "FIS Planica 2025 final competition",
            "scope": "final round displayed average longitudinal wind",
            "min_m_s": -0.24,
            "max_m_s": 0.58,
            "average_m_s": 0.24,
            "interpretation": "positive=headwind; common broadcast range",
            "url": "https://medias3.fis-ski.com/pdf/2025/JP/3190/2025JP3190RL.pdf",
        },
        {
            "source": "FIS Planica 2024 competition",
            "scope": "round 1 displayed average longitudinal wind",
            "min_m_s": -0.41,
            "max_m_s": 0.25,
            "average_m_s": -0.17,
            "interpretation": "positive=headwind; common broadcast range",
            "url": "https://medias2.fis-ski.com/pdf/2024/JP/3188/2024JP3188RL.pdf",
        },
        {
            "source": "FIS Planica 2024 competition",
            "scope": "final round displayed average longitudinal wind",
            "min_m_s": -1.00,
            "max_m_s": -0.22,
            "average_m_s": -0.62,
            "interpretation": "positive=headwind; common broadcast range",
            "url": "https://medias2.fis-ski.com/pdf/2024/JP/3188/2024JP3188RL.pdf",
        },
        {
            "source": "local 203-flight Planica archive",
            "scope": "individual zone longitudinal values",
            "min_m_s": -1.78,
            "max_m_s": 2.44,
            "average_m_s": "",
            "interpretation": "motivates extended -2 to +2 engineering grid",
            "url": "local combined_dataset.npz",
        },
        {
            "source": "Jung et al. 2019 optimisation",
            "scope": "research wind scenarios",
            "min_m_s": -4.0,
            "max_m_s": 4.0,
            "average_m_s": "",
            "interpretation": "research envelope; not normal competition lookup",
            "url": "https://pubmed.ncbi.nlm.nih.gov/30940358/",
        },
    ]


def evidence_rows() -> list[dict[str, object]]:
    return [
        {
            "source": "Jung, Mueller, Staat 2019",
            "finding_used": "headwind lowers optimum ski AoA; tailwind raises it; flying-hill optimum adjustments were 0-4.9 deg and changed distance by up to 6.4 m",
            "role": "direction and bound, not a universal linear slope",
            "url": "https://pubmed.ncbi.nlm.nih.gov/30940358/",
        },
        {
            "source": "Jung, Mueller, Virmavirta 2021",
            "finding_used": "wind effect depends on speed, direction, location, athlete/equipment aerodynamics, hill profile; recommends kinematic+wind samples at least every 10 m",
            "role": "10 m readable resolution and mechanistic wind-vector treatment",
            "url": "https://www.sciencedirect.com/science/article/pii/S002192902100364X/pdf",
        },
        {
            "source": "Virmavirta, Kivekaes 2022",
            "finding_used": "early local wind can have a reverse distance effect dependent on drag/lift polar; turnover about 31-33 m in the modelled 133 m jump",
            "role": "prevents a universal early-flight wind prescription",
            "url": "https://jyx.jyu.fi/bitstream/handle/123456789/80866/1-s2.0-S0021929022001531-main.pdf",
        },
        {
            "source": "Barnes, Tuplin, Walker 2022",
            "finding_used": "robust full-system posture near alpha 30, beta 10, hip 170-180, V 30-40; efficient early and lift-oriented late",
            "role": "safe posture anchors; hill was not Planica",
            "url": "https://journals.sagepub.com/doi/full/10.1177/17543371221111625",
        },
        {
            "source": "Virmavirta, Kivekaes 2019",
            "finding_used": "typical ski AoA 25-40, V about 25-30; isolated-ski edge optimum about 5-10 deg under selected conditions",
            "role": "external plausibility envelope and roll-frame warning",
            "url": "https://link.springer.com/article/10.1007/s12283-019-0298-1",
        },
        {
            "source": "Cao et al. 2022",
            "finding_used": "isolated-ski optimal attitude depends strongly on required lift; AoA is the dominant variable",
            "role": "rejects a single lift-independent ideal angle",
            "url": "https://www.mdpi.com/2079-7737/11/9/1362",
        },
        {
            "source": "Hu, Tang, Liu 2024",
            "finding_used": "lateral wind effects small below 3 m/s and grow materially above 4.5 m/s; asymmetry reduces aerodynamic performance",
            "role": "crosswind threshold and symmetry rule",
            "url": "https://www.mdpi.com/2076-3417/14/4/1390",
        },
        {
            "source": "Vodicar, Jost 2011",
            "finding_used": "Planica field analysis at 17, 75, 120 m found better groups higher at 75 and 120 m and better aerodynamic positions",
            "role": "Planica-specific evidence that position and trajectory must be analysed by distance",
            "url": "https://hrcak.srce.hr/en/69605",
        },
    ]


def main() -> None:
    references = distance_reference_rows()
    write_rows(OUT / "distance_reference_5m.csv", references)
    write_rows(OUT / "distance_longitudinal_guide.csv", longitudinal_rows(references))
    write_rows(OUT / "wind_vector_sensitivity.csv", vector_sensitivity_rows(references))
    write_rows(OUT / "competition_wind_range_basis.csv", wind_range_rows())
    write_rows(OUT / "distance_guide_evidence.csv", evidence_rows())
    (OUT / "distance_wind_lookup.md").write_text(
        readable_guide(references), encoding="utf-8"
    )
    summary = {
        "distance_step_m": 5,
        "readable_lookup_step_m": 10,
        "distance_max_m": int(references[-1]["distance_m"]),
        "longitudinal_grid_m_s": [float(LONGITUDINAL_M_S[0]), 0.25, float(LONGITUDINAL_M_S[-1])],
        "positive_longitudinal_is": "headwind",
        "reference_cohort": "102 long-flight reference jumps from 203 accepted Planica flights",
        "alpha_engineering_slope_deg_per_m_s": ENGINEERING_ALPHA_SLOPE_DEG_PER_M_S,
        "alpha_slope_status": "explicit interpolation prior, not a measured universal optimum",
        "published_flying_hill_maximum_optimum_alpha_shift_deg": PUBLISHED_MAX_ALPHA_SHIFT_DEG,
        "normal_display_range_m_s": [-1.0, 1.0],
        "extended_local_engineering_range_m_s": [-2.0, 2.0],
        "research_only_range_m_s": [-4.0, 4.0],
        "important_wind_dimensions": [
            "longitudinal speed and sign",
            "distance/location",
            "vertical-plane direction offset",
            "independent updraft/downdraft",
            "crosswind magnitude",
            "gust/turbulence scale",
            "athlete/equipment aerodynamic polar",
        ],
    }
    (OUT / "distance_guide_summary.json").write_text(
        json.dumps(summary, indent=2), encoding="utf-8"
    )
    print(
        f"Wrote {len(references)} distance rows, "
        f"{len(references) * len(LONGITUDINAL_M_S)} longitudinal rows, and "
        f"{len(vector_sensitivity_rows(references))} vector-sensitivity rows."
    )


if __name__ == "__main__":
    main()
