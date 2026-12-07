#!/usr/bin/env python3
"""Render an auditable takeoff-to-landing video from raw JSON and fused CSV results.

The skeleton and ski geometry are the unchanged per-frame detections.  The side panel reads
the independently exported fusion CSV, so it is easy to see where a raw frame agrees with the
multi-pass estimate and where the measurement is uncertain or unsupported.
"""
from __future__ import annotations

import argparse
import csv
import json
import math
import shutil
import subprocess
import sys
from pathlib import Path

import cv2
import numpy as np

from skijump_angles import LANDMARK_NAMES, SKELETON


PANEL_W = 440
BG = (24, 25, 28)
WHITE = (235, 235, 235)
MUTED = (155, 160, 168)
GREEN = (80, 220, 100)
AMBER = (30, 190, 245)
RED = (70, 80, 245)

FIELDS = (
    ("body_to_ski_angle_2d", "Body-ski", "angle", (0, 80), (230, 215, 70)),
    ("knee_angle_2d", "Knee", "knee_angle", (120, 180), (70, 205, 90)),
    ("hip_angle_2d", "Hip", "hip_angle", (100, 180), (205, 90, 215)),
    ("ski_v_angle_2d", "Ski V", "ski_v_angle_2d", (0, 80), (80, 150, 245)),
)


def number(value):
    """Parse an optional CSV/JSON numeric value."""
    if value in (None, "", "null"):
        return None
    try:
        value = float(value)
        return value if math.isfinite(value) else None
    except (TypeError, ValueError):
        return None


def text(img, value, xy, scale=.55, colour=WHITE, thickness=1):
    cv2.putText(img, str(value), xy, cv2.FONT_HERSHEY_SIMPLEX, scale, colour,
                thickness, cv2.LINE_AA)


def load_fusion_csv(path):
    with open(path, newline="", encoding="utf-8") as f:
        rows = list(csv.DictReader(f))
    for row in rows:
        row["normalized_jump_phase"] = number(row["normalized_jump_phase"])
    return sorted(rows, key=lambda r: r["normalized_jump_phase"])


def replay_clock(diagnostics):
    """Return replay-phase and matched-primary-phase control arrays."""
    points = diagnostics["alignment"].get("control_points", [])
    rx = np.array([0.0] + [p["replay_phase"] for p in points] + [1.0], float)
    py = np.array([0.0] + [p["primary_phase"] for p in points] + [1.0], float)
    keep = np.r_[True, np.diff(rx) > 1e-8]
    return rx[keep], py[keep]


def fused_at(rows, phase, field):
    """Interpolate only between supported neighbouring fusion rows.

    Missing endpoints deliberately stop interpolation, preserving frontal-view gaps in the
    body-to-ski curve rather than drawing a plausible-looking invented value.
    """
    phases = np.array([r["normalized_jump_phase"] for r in rows], float)
    if phase < phases[0] - 1e-8 or phase > phases[-1] + 1e-8:
        return None, None, None, None
    j = int(np.searchsorted(phases, phase))
    if j <= 0:
        candidates = [(0, abs(phase - phases[0]))]
    elif j >= len(rows):
        candidates = [(len(rows) - 1, abs(phase - phases[-1]))]
    else:
        candidates = [(j - 1, abs(phase - phases[j - 1])), (j, abs(phase - phases[j]))]

    if 0 < j < len(rows):
        a, b = rows[j - 1], rows[j]
        va, vb = number(a.get(field)), number(b.get(field))
        ua, ub = number(a.get(field + ".uncertainty")), number(b.get(field + ".uncertainty"))
        gap = b["normalized_jump_phase"] - a["normalized_jump_phase"]
        if va is not None and vb is not None and gap <= .05:
            f = (phase - a["normalized_jump_phase"]) / max(gap, 1e-9)
            value = va + f * (vb - va)
            unc = None if ua is None or ub is None else ua + f * (ub - ua)
            near = a if f < .5 else b
            return value, unc, near.get(field + ".n_observations"), near.get(field + ".sources")

    # Permit an exact/very-near grid point but never jump across a missing interval.
    k, distance = min(candidates, key=lambda x: x[1])
    value = number(rows[k].get(field))
    if value is not None and distance <= .011:
        return (value, number(rows[k].get(field + ".uncertainty")),
                rows[k].get(field + ".n_observations"), rows[k].get(field + ".sources"))
    return None, None, None, None


def point_record(sample):
    body = sample.get("body") or {}
    raw = body.get("keypoints_2d") or {}
    points, visibility = {}, {}
    for name in LANDMARK_NAMES:
        value = raw.get(name)
        if value and len(value) >= 4:
            points[name] = np.array(value[:2], float)
            visibility[name] = float(value[3])
    return points, visibility


def landing_metrics(sample):
    """Return image-plane hip height above the ski and ankle separation, in body lengths."""
    points, _ = point_record(sample)
    needed = ("left_hip", "right_hip", "left_ankle", "right_ankle",
              "left_shoulder", "right_shoulder")
    hip_height = None
    if all(name in points for name in needed):
        hip = (points["left_hip"] + points["right_hip"]) / 2
        ankle = (points["left_ankle"] + points["right_ankle"]) / 2
        shoulder = (points["left_shoulder"] + points["right_shoulder"]) / 2
        body_length = float(np.linalg.norm(shoulder - ankle))
        vectors = []
        for side in ("left", "right"):
            ski = (sample.get("skis") or {}).get(side)
            if ski and ski.get("tail") and ski.get("tip"):
                vector = np.asarray(ski["tip"], float) - np.asarray(ski["tail"], float)
                if np.linalg.norm(vector) > 1:
                    vectors.append(vector / np.linalg.norm(vector))
        if vectors and body_length > 1:
            body = shoulder - ankle
            vectors = [v if np.dot(v, body) >= 0 else -v for v in vectors]
            u = np.mean(vectors, axis=0)
            u /= max(np.linalg.norm(u), 1e-9)
            normal = np.array([-u[1], u[0]])
            if normal[1] > 0:              # image y grows downward; choose the upward normal
                normal = -normal
            hip_height = float(np.dot(hip - ankle, normal) / body_length)
    ankle_separation = number(((sample.get("body") or {}).get("distances_rel_2d") or {}).get(
        "ankle_separation"))
    return hip_height, ankle_separation


def draw_angle_arc(img, center, p1, p2, colour, radius=24):
    """Draw the smaller image-plane angle between two rays."""
    a1 = math.degrees(math.atan2(p1[1] - center[1], p1[0] - center[0])) % 360
    a2 = math.degrees(math.atan2(p2[1] - center[1], p2[0] - center[0])) % 360
    delta = (a2 - a1) % 360
    if delta > 180:
        a1, a2 = a2, a1
        delta = 360 - delta
    cv2.ellipse(img, tuple(np.round(center).astype(int)), (radius, radius), 0,
                a1, a1 + delta, colour, 2, cv2.LINE_AA)


def draw_raw_geometry(frame, sample):
    """Overlay the exact landmarks/skis that produced the raw numerical measurements."""
    points, vis = point_record(sample)
    if not points:
        text(frame, "RAW POSE NOT AVAILABLE", (22, 42), .72, RED, 2)
        return
    for a, b in SKELETON:
        na, nb = LANDMARK_NAMES[a], LANDMARK_NAMES[b]
        if na in points and nb in points and min(vis[na], vis[nb]) > .2:
            cv2.line(frame, tuple(points[na].astype(int)), tuple(points[nb].astype(int)),
                     (0, 240, 240), 2, cv2.LINE_AA)
    for name, p in points.items():
        if vis[name] > .2:
            cv2.circle(frame, tuple(p.astype(int)), 3, (60, 70, 250), -1, cv2.LINE_AA)

    box = sample.get("subject_box")
    if box and box.get("xyxy_px"):
        x0, y0, x1, y1 = map(int, box["xyxy_px"])
        cv2.rectangle(frame, (x0, y0), (x1, y1), (245, 215, 40), 2)

    skis = sample.get("skis") or {}
    ski_vectors = []
    for side in ("left", "right"):
        ski = skis.get(side)
        if not ski or not ski.get("tail") or not ski.get("tip"):
            continue
        tail, tip = np.array(ski["tail"], float), np.array(ski["tip"], float)
        cv2.line(frame, tuple(tail.astype(int)), tuple(tip.astype(int)),
                 (60, 235, 70), 4, cv2.LINE_AA)
        vector = tip - tail
        if np.linalg.norm(vector) > 1:
            ski_vectors.append(vector / np.linalg.norm(vector))

    needed = ("left_ankle", "right_ankle", "left_shoulder", "right_shoulder")
    if all(x in points for x in needed):
        ankle = (points["left_ankle"] + points["right_ankle"]) / 2
        shoulder = (points["left_shoulder"] + points["right_shoulder"]) / 2
        body = shoulder - ankle
        cv2.line(frame, tuple(ankle.astype(int)), tuple(shoulder.astype(int)),
                 (40, 50, 250), 3, cv2.LINE_AA)
        if ski_vectors:
            oriented = [v if np.dot(v, body) >= 0 else -v for v in ski_vectors]
            ski_dir = np.mean(oriented, axis=0)
            ski_dir /= max(np.linalg.norm(ski_dir), 1e-9)
            endpoint = ankle + ski_dir * min(90, np.linalg.norm(body))
            cv2.line(frame, tuple(ankle.astype(int)), tuple(endpoint.astype(int)),
                     (60, 235, 70), 2, cv2.LINE_AA)
            draw_angle_arc(frame, ankle, shoulder, endpoint, (245, 245, 245), 34)

    # Joint arcs make it possible to visually verify the headline knee/hip numbers.
    for side in ("left", "right"):
        hip, knee, ankle = (points.get(f"{side}_{x}") for x in ("hip", "knee", "ankle"))
        shoulder = points.get(f"{side}_shoulder")
        if hip is not None and knee is not None and ankle is not None:
            draw_angle_arc(frame, knee, hip, ankle, (70, 220, 110), 20)
        if shoulder is not None and hip is not None and knee is not None:
            draw_angle_arc(frame, hip, shoulder, knee, (220, 100, 220), 23)

    hip_height, _ = landing_metrics(sample)
    if hip_height is not None and "left_hip" in points and "right_hip" in points:
        hip = (points["left_hip"] + points["right_hip"]) / 2
        text(frame, f"hip {hip_height:+.2f} L above ski",
             tuple((hip + np.array([10, -12])).astype(int)), .43, WHITE, 1)

    text(frame, "raw pose + skis", (18, 31), .62, WHITE, 2)


def agreement_colour(raw, fused, uncertainty):
    if raw is None or fused is None or uncertainty is None:
        return MUTED
    difference = abs(raw - fused)
    if difference <= uncertainty:
        return GREEN
    if difference <= 2 * uncertainty:
        return AMBER
    return RED


def contiguous(values):
    groups, current = [], []
    for item in values:
        if item is None:
            if current:
                groups.append(current)
                current = []
        else:
            current.append(item)
    if current:
        groups.append(current)
    return groups


def draw_chart(panel, rows, phase, field, label, limits, colour, y0):
    x0, width, height = 24, PANEL_W - 48, 75
    lo, hi = limits
    cv2.rectangle(panel, (x0, y0), (x0 + width, y0 + height), (52, 54, 60), 1)
    text(panel, label, (x0 + 4, y0 + 15), .42, MUTED)
    text(panel, f"{lo:g}", (x0 + 3, y0 + height - 4), .34, MUTED)
    text(panel, f"{hi:g}", (x0 + 3, y0 + 29), .34, MUTED)

    def xy(p, value):
        x = x0 + int(np.clip(p, 0, 1) * width)
        y = y0 + height - int(np.clip((value - lo) / (hi - lo), 0, 1) * height)
        return x, y

    series = []
    for row in rows:
        value = number(row.get(field))
        series.append(None if value is None else (row["normalized_jump_phase"], value))
    for group in contiguous(series):
        if len(group) >= 2:
            cv2.polylines(panel, [np.array([xy(*p) for p in group], np.int32)], False,
                          colour, 2, cv2.LINE_AA)
    cursor = x0 + int(np.clip(phase, 0, 1) * width)
    cv2.line(panel, (cursor, y0), (cursor, y0 + height), (210, 210, 210), 1)
    current, unc, _, _ = fused_at(rows, phase, field)
    if current is not None:
        cv2.circle(panel, xy(phase, current), 4, WHITE, -1, cv2.LINE_AA)
        if unc is not None:
            _, yu = xy(phase, current + unc)
            _, yl = xy(phase, current - unc)
            cv2.line(panel, (cursor, yu), (cursor, yl), WHITE, 1, cv2.LINE_AA)


def make_panel(sample, rows, physical_phase):
    panel = np.full((720, PANEL_W, 3), BG, np.uint8)
    source = (sample.get("source_pass") or "unknown").upper()
    text(panel, f"{source}  t={sample['time']:.1f}s", (22, 34), .75, WHITE, 2)
    text(panel, f"aligned jump phase {physical_phase:.3f}", (22, 61), .55, WHITE)
    text(panel, f"view: {sample.get('view') or 'n/a'}", (22, 87), .52, MUTED)
    prop = number(sample.get("proportion_consistency"))
    text(panel, f"body-ratio consistency: {prop:.2f}" if prop is not None else
         "body-ratio consistency: n/a", (22, 110), .47, MUTED)

    hip_height, ankle_separation = landing_metrics(sample)
    hip_s = "n/a" if hip_height is None else f"{hip_height:+.2f} L"
    ankle_s = "n/a" if ankle_separation is None else f"{ankle_separation:.2f} L"
    text(panel, f"hip above ski: {hip_s}   ankle split: {ankle_s}",
         (22, 133), .42, AMBER if physical_phase >= .96 else MUTED)
    if physical_phase > 1.0:
        text(panel, "POST-CONTACT: raw landing pose (fusion ends at contact)",
             (22, 153), .39, AMBER, 1)

    text(panel, "raw       fused +/- disagreement", (148, 171), .39, MUTED)
    y = 198
    for field, label, raw_name, _, _ in FIELDS:
        raw = number(sample.get(raw_name))
        fused, unc, n, sources = fused_at(rows, physical_phase, field)
        colour = agreement_colour(raw, fused, unc)
        text(panel, label, (22, y), .48, WHITE)
        raw_s = "n/a" if raw is None else f"{raw:5.1f}"
        fused_s = "n/a" if fused is None else f"{fused:5.1f}"
        unc_s = "" if unc is None else f" +/- {unc:4.1f}"
        text(panel, raw_s, (154, y), .48, colour, 2)
        text(panel, fused_s + unc_s, (235, y), .48, colour, 2)
        if n:
            text(panel, f"n={n} {sources or ''}", (235, y + 17), .31, MUTED)
        y += 42

    text(panel, "green: within uncertainty", (22, 367), .37, GREEN)
    text(panel, "amber: 1-2x uncertainty", (166, 367), .37, AMBER)
    text(panel, "red: >2x uncertainty", (325, 367), .37, RED)
    for k, (field, label, _, limits, colour) in enumerate(FIELDS):
        draw_chart(panel, rows, physical_phase, field, label, limits, colour, 382 + k * 82)
    return panel


def title_card(width, height, heading, subtitle):
    card = np.full((height, width, 3), BG, np.uint8)
    size = cv2.getTextSize(heading, cv2.FONT_HERSHEY_SIMPLEX, 1.15, 2)[0]
    text(card, heading, ((width - size[0]) // 2, height // 2 - 8), 1.15, WHITE, 2)
    size = cv2.getTextSize(subtitle, cv2.FONT_HERSHEY_SIMPLEX, .62, 1)[0]
    text(card, subtitle, ((width - size[0]) // 2, height // 2 + 34), .62, MUTED)
    return card


def render(video, analysis, fusion_csv, output, output_fps=10.0):
    with open(analysis, encoding="utf-8") as f:
        result = json.load(f)
    rows = load_fusion_csv(fusion_csv)
    rx, py = replay_clock(result["fusion_diagnostics"])
    pass_limits = {}
    profile_passes = result["analysis_profile"]["passes"]
    primary_name = profile_passes[0]["name"]
    for record in profile_passes:
        landing_end = max(end for start, end, label in record["phases"] if label == "landing")
        # The distant live view loses the athlete immediately after contact; the replay remains
        # large and trustworthy through the landing follow-through.
        end = record["landing"] if record["name"] == primary_name else landing_end
        pass_limits[record["name"]] = (record["takeoff"], end)
    samples = [d for d in result["data"] if d.get("source_pass") in pass_limits
               and pass_limits[d["source_pass"]][0] <= d["time"] <=
               pass_limits[d["source_pass"]][1] + 1e-6]
    passes = {name: sorted([d for d in samples if d["source_pass"] == name],
                           key=lambda d: d["frame"]) for name in ("primary", "replay")}

    cap = cv2.VideoCapture(str(video))
    if not cap.isOpened():
        raise RuntimeError(f"cannot open {video}")
    width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    canvas_w = width + PANEL_W
    if height != 720:
        raise RuntimeError("renderer currently expects the 720p analysis coordinates")
    ffmpeg = shutil.which("ffmpeg")
    if not ffmpeg:
        # imageio-ffmpeg is commonly bundled with Python video environments on Windows even
        # when the executable was not added to the user's global PATH.
        try:
            from imageio_ffmpeg import get_ffmpeg_exe
            ffmpeg = get_ffmpeg_exe()
        except (ImportError, RuntimeError):
            ffmpeg = None
    if not ffmpeg:
        raise RuntimeError("ffmpeg or imageio-ffmpeg is required for an H.264 output")
    cmd = [ffmpeg, "-y", "-v", "error", "-f", "rawvideo", "-pix_fmt", "bgr24",
           "-s", f"{canvas_w}x{height}", "-r", f"{output_fps:g}", "-i", "-",
           "-an", "-c:v", "libx264", "-preset", "medium", "-crf", "18",
           "-pix_fmt", "yuv420p", "-movflags", "+faststart", str(output)]
    proc = subprocess.Popen(cmd, stdin=subprocess.PIPE, stderr=subprocess.PIPE)
    written = 0
    try:
        for pass_index, name in enumerate(("primary", "replay")):
            group = passes[name]
            if not group:
                continue
            heading = "LIVE / PRIMARY JUMP" if name == "primary" else "SLOW-MOTION REPLAY"
            subtitle = ("takeoff to first contact - distant tracking ends here" if name == primary_name
                        else "takeoff through landing follow-through - raw geometry vs fused CSV")
            card = title_card(canvas_w, height, heading, subtitle)
            for _ in range(6):
                proc.stdin.write(card.tobytes())
                written += 1
            cap.set(cv2.CAP_PROP_POS_FRAMES, int(group[0]["frame"]))
            current = int(group[0]["frame"])
            for sample in group:
                target = int(sample["frame"])
                while current < target:
                    if not cap.grab():
                        raise RuntimeError(f"decode failed before frame {target}")
                    current += 1
                ok, frame = cap.read()
                current += 1
                if not ok:
                    raise RuntimeError(f"decode failed at frame {target}")
                draw_raw_geometry(frame, sample)
                raw_phase = float(sample["normalized_jump_phase"])
                if name == "primary" or raw_phase > 1.0:
                    physical = raw_phase
                else:
                    physical = float(np.interp(raw_phase, rx, py))
                panel = make_panel(sample, rows, physical)
                canvas = np.hstack([frame, panel])
                proc.stdin.write(canvas.tobytes())
                written += 1
    finally:
        cap.release()
        if proc.stdin:
            proc.stdin.close()
        error = proc.stderr.read().decode("utf-8", "replace") if proc.stderr else ""
        code = proc.wait()
    if code:
        raise RuntimeError(f"ffmpeg failed ({code}): {error.strip()}")
    return written, written / output_fps


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    here = Path(__file__).resolve().parent
    ap.add_argument("--video", type=Path, default=here / "sj.mp4")
    ap.add_argument("--analysis", type=Path, default=here / "sj.posture.fused.json")
    ap.add_argument("--fusion-csv", type=Path, default=here / "sj.posture.fused.csv")
    ap.add_argument("-o", "--output", type=Path,
                    default=here / "sj_posture_fused_check_h264.mp4")
    ap.add_argument("--fps", type=float, default=10.0)
    args = ap.parse_args()
    frames, duration = render(args.video, args.analysis, args.fusion_csv, args.output, args.fps)
    print(f"[done] {frames} frames, {duration:.1f}s -> {args.output}", file=sys.stderr)


if __name__ == "__main__":
    main()
