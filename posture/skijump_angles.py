#!/usr/bin/env python3
"""
skijump_angles.py - measure the body-to-ski angle of a ski jumper in flight.

Input : a local video file or a URL (YouTube etc., downloaded with yt-dlp)
Output: JSON with one data point every --step seconds (default 0.1 s) in the
        selected scope (airborne by default; all guided phases for a profile):
        time, angle between body line and skis, all 33 body
        keypoints (2-D image + 3-D model estimate), joint angles, posture measures,
        segment angles relative to the skis, centre of mass, ski geometry; plus flight
        segments with statistics, take-off / landing estimates, camera shots, and
        broadcast information read from the on-screen graphics (OCR: athlete, nation,
        speed, distances, gate ...), and the video metadata.

Pipeline (per sampled frame)
  1. shot-cut detection (HSV histogram distance)        -> resets tracking
  2. person localisation + 2D pose (MediaPipe PoseLandmarker, heavy model),
     using tracked crops, optical-flow box propagation and detector-guided candidates;
     broadcast profiles can exclude portraits/overlays and restrict subject regions
  3. ski detection: line segments (FastLineDetector / LSD) in a region around
     the feet, with the jumper's own limbs masked out; segments must be
     collinear with a boot (heel / ankle / toe) -> dominant orientation per ski
  4. body line  = mid-ankle -> mid-shoulder   (also mid-ankle -> mid-hip)
     angle      = angle between body line and ski axis in the image plane
  5. view check (side / oblique / frontal).  In frontal views the 2-D angle is
     meaningless, so it is reported as null.
  6. airborne classification (legs extended + skis at the feet + small
     body-ski angle), temporal clean-up, split into flight segments.
  7. full-body measures, camera motion (phase correlation), overlay OCR (RapidOCR).

The angle is a 2-D (image-plane) measurement: it is exact for a pure side
view and increasingly distorted as the camera moves towards the front/back.

Usage
  python skijump_angles.py https://www.youtube.com/watch?v=Wij38rVUTEY -o out.json
  python skijump_angles.py jump.mp4 -o out.json --debug-video dbg.mp4 --plot plot.png
  python skijump_angles.py jump.mp4 --start 60 --end 90 --all-frames

Requirements:  pip install opencv-contrib-python mediapipe numpy yt-dlp
               rapidocr-onnxruntime (overlay text, optional), matplotlib (--plot)

READER'S MAP
------------
The script is long because it keeps the complete analysis in one portable file.  A useful
way to read it is by following this call chain:

  main()
    -> resolve_video()             choose/download the input video
    -> analyse_video()             sample frames and maintain all temporal state
         -> analyse_frame()        locate one athlete, estimate pose, find skis, measure angles
         -> postprocess()          clean the time series and identify airborne segments
    -> build_json()                turn internal Sample objects into the public output schema
         -> _fused_timeline()      align replay posture with primary-pass image location
    -> dump_json()/write_csv()/save_plot()

The major sections below appear in approximately that order:

  * ANALYSIS_PROFILES: optional video-specific timing and subject-selection hints.
  * PoseEstimator: MediaPipe person detection, pose estimation, and identity continuity.
  * SkiDetector: line-based ski-axis detection around the boots.
  * body_measures(): detailed 2-D/3-D joint, segment, and centre-of-mass calculations.
  * Sample/analyse_frame(): the internal result for one sampled frame.
  * postprocess(): temporal gap filling, segment detection, outlier rejection, smoothing.
  * build_json(): summaries, shots, per-sample records, and replay/primary fusion.

`Sample` is the central internal data object.  Normal fields such as `angle` and `pose_ok`
are small scalar results.  Fields beginning with `_` hold large NumPy arrays or detector
details used while processing; build_json() converts the useful parts to JSON-friendly data.
"""
from __future__ import annotations

import argparse
import json
import math
import os
import re
import shutil
import subprocess
import sys
import urllib.request
from dataclasses import dataclass, field, asdict
from pathlib import Path

import cv2
import numpy as np

# --------------------------------------------------------------------------- #
# models
# --------------------------------------------------------------------------- #
MODEL_URLS = {
    "pose_heavy": "https://storage.googleapis.com/mediapipe-models/pose_landmarker/"
                  "pose_landmarker_heavy/float16/latest/pose_landmarker_heavy.task",
    "pose_full": "https://storage.googleapis.com/mediapipe-models/pose_landmarker/"
                 "pose_landmarker_full/float16/latest/pose_landmarker_full.task",
    "detector": "https://storage.googleapis.com/mediapipe-models/object_detector/"
                "efficientdet_lite2/float32/latest/efficientdet_lite2.tflite",
}


# Broadcast-specific guidance is deliberately explicit.  Generic person detectors cannot
# know that the moving jumper is the subject while a large, perfectly clear portrait of the
# same athlete is composited in the lower-left corner.  The profile limits analysis to the
# two useful passes, documents the manually verified phase boundaries, and supplies only
# coarse search regions; every reported joint still comes from the pose model.

## zabelezimo podatke
ANALYSIS_PROFILES = {
    "domen-planica-2025": {
        "subject": {"name": "Domen Prevc", "nation": "SLO"},
        "anthropometry_reference": {
            "reported_height_m": 1.77,
            "status": "secondary-source reference only; not imposed on pose landmarks",
            "sources": [
                "https://www.skijumping.pl/zawodnicy/2523/domen-prevc/",
                "https://www.skispringen.com/athlet/domen-prevc/",
            ],
            "use": "Height cannot validate projected joint angles. Fusion instead checks that "
                   "the subject's estimated limb and torso ratios remain constant across views.",
        },
        # Published facts are context only; they do not influence pose estimation.
        "event": {
            "name": "FIS Ski Jumping World Cup final",
            "place": "Planica (SLO)",
            "date": "2025-03-30",
            "official_result": {
                "distance_m": 254.5,
                "inrun_speed_kmh": 103.1,
                "gate": 12,
                "wind_mps": 0.32,
                "wind_points": -4.6,
                "round_points": 245.3,
            },
            "hill": {
                "name": "Letalnica Bratov Gorisek",
                "hill_size_m": 240.0,
                "k_point_m": 200.0,
                "inrun_angle_deg": 35.10,
                "takeoff_angle_deg": 11.50,
                "takeoff_length_m": 8.0,
                "landing_profile_angle_deg": 33.20,
                "landing_angle_at_hs_deg": 29.60,
                "vertical_drop_h_m": 102.0,
                "horizontal_distance_n_m": 170.45,
            },
            "sources": {
                "official_results": "https://medias3.fis-ski.com/pdf/2025/JP/3190/2025JP3190RL.pdf",
                "fis_report": "https://www.fis-ski.com/ski-jumping/news/2024-25/"
                              "prevc-produces-astounding-world-record-as-lanisek-wins-in-planica",
                "hill_certificate": "https://medias3.fis-ski.com/pdf/homologations/JP/"
                                    "SLO/FLY3_SLO_Planica_HS240.pdf",
            },
        },
        # A pass is one view of the same jump.  `takeoff` and `landing` are visually checked
        # anchors used to map both passes onto a shared normalized phase (0 -> 1).

        ## timestamps kdaj se zacne doloena faza, za skok in za replay skoka
        "passes": [
            {
                "name": "primary",
                "start": 15.9,
                "end": 31.2,
                "takeoff": 21.7,
                "landing": 27.0,
                "phases": [
                    # zacetek in konec faze
                    (15.9, 21.4, "inrun"),
                    (21.4, 22.2, "takeoff"),
                    (22.2, 26.8, "flight"),
                    (26.8, 27.4, "landing"),
                    (27.4, 31.2, "outrun"),
                ],
            },
            {
                "name": "replay",
                "start": 57.7,
                "end": 81.5,
                "takeoff": 59.2,
                "landing": 79.7,
                "phases": [
                    (57.7, 58.9, "inrun"),
                    (58.9, 60.3, "takeoff"),
                    (60.3, 78.9, "flight"),
                    (78.9, 80.5, "landing"),
                    (80.5, 81.5, "outrun"),
                ],
            },
        ],
        # All guide coordinates are fractions of frame width/height.
        # `allowed` ... a coarse search rectangle (torquoise),
        # `target` ... the expected centre, and
        # `exclude` ... removes overlays / ignore certain frame parts
        # They only choose the person candidate; they never supply or alter body joints.
        "subject_guides": [
            # The lower-left broadcast portrait occupies x < .28, y > .43.  The moving
            # jumper remains near the middle of the ramp during this shot.
            {"start": 15.9, "end": 20.0, "allowed": (.20, .02, .62, .80),
             "target": (.35, .45), "exclude": [(0.0, .43, .28, 1.0)]},
            {"start": 20.0, "end": 22.9, "allowed": (.10, .02, .90, .95),
             "target": (.43, .45), "exclude": []},
            {"start": 22.9, "end": 31.2, "allowed": (.10, .02, .90, .95),
             "target": (.48, .48), "exclude": []},
            {"start": 57.7, "end": 81.5, "allowed": (.03, .01, .97, .98),
             "target": (.50, .48), "exclude": []},
        ],
        "timing_note": "Replay phase is aligned to the primary pass using visually checked "
                       "takeoff and first-contact anchors; interpolation is a phase mapping, "
                       "not a claim that replay speed is perfectly constant.",
    },
}




def profile_guide(profile, t: float):
    """Return pass/phase/ROI guidance and replay alignment metadata for video time *t*."""
    if not profile:
        return None
    # Find which recorded view (live pass or replay) contains this timestamp.
    ps = next((p for p in profile["passes"] if p["start"] <= t < p["end"]), None)
    if ps is None:
        return None
    # Phase labels are descriptive; the subject guide below controls person selection.
    phase = next((name for a, b, name in ps["phases"] if a <= t < b), None)
    guide = next((g for g in profile.get("subject_guides", [])
                  if g["start"] <= t < g["end"]), {})
    # Put passes with different playback speeds on one common scale:
    # takeoff = 0, first landing contact = 1.
    denom = max(ps["landing"] - ps["takeoff"], 1e-6)
    jump_phase = (t - ps["takeoff"]) / denom
    primary = profile["passes"][0]
    # canonical_time answers: "where would this replay frame lie on the live-pass clock?"
    canonical = primary["takeoff"] + jump_phase * (primary["landing"] - primary["takeoff"])
    return {
        "pass": ps["name"], "phase": phase,
        "jump_phase": round(float(jump_phase), 5),
        "canonical_time": round(float(canonical), 3),
        "allowed": guide.get("allowed"), "target": guide.get("target"),
        "exclude": guide.get("exclude", []),
    }


def ensure_model(name: str, model_dir: Path) -> Path:
    """Return a local MediaPipe model path, downloading the model on first use."""
    model_dir.mkdir(parents=True, exist_ok=True)
    url = MODEL_URLS[name]
    p = model_dir / url.rsplit("/", 1)[-1]
    if not p.exists():
        print(f"[models] downloading {p.name} ...", file=sys.stderr)
        tmp = p.with_suffix(".part")
        urllib.request.urlretrieve(url, tmp)
        tmp.replace(p)
    return p


# --------------------------------------------------------------------------- #
# video input
# --------------------------------------------------------------------------- #
def resolve_video(src: str, cache_dir: Path, max_height: int = 720):
    """Return (local video path, yt-dlp info dict or None); download if src is a URL."""
    if os.path.exists(src):
        return Path(src), None
    if not src.lower().startswith(("http://", "https://")):
        raise FileNotFoundError(src)
    cache_dir.mkdir(parents=True, exist_ok=True)
    try:
        import yt_dlp  # noqa: F401
        use_module = True
    except ImportError:
        use_module = False
        if not shutil.which("yt-dlp"):
            raise RuntimeError("URL input needs yt-dlp:  pip install yt-dlp")
    # prefer H.264 (avc1): OpenCV cannot decode AV1/VP9 on many installs
    fmt = (f"bv*[vcodec^=avc1][height<={max_height}]/"
           f"b[vcodec^=avc1][height<={max_height}]/"
           f"bv*[height<={max_height}]/b[height<={max_height}]/b")
    outtmpl = str(cache_dir / "%(id)s.%(ext)s")
    if use_module:
        import yt_dlp
        opts = {"format": fmt, "outtmpl": outtmpl, "merge_output_format": "mp4",
                "retries": 10, "fragment_retries": 10, "quiet": True, "noprogress": True}
        last = None
        for _ in range(4):                      # YouTube sometimes 403s mid-way; resume
            try:
                with yt_dlp.YoutubeDL(opts) as ydl:
                    info = ydl.extract_info(src, download=True)
                    path = Path(ydl.prepare_filename(info))
                break
            except Exception as e:              # pragma: no cover
                last = e
        else:
            raise RuntimeError(f"download failed: {last}")
        if not path.exists():
            cands = sorted(cache_dir.glob(f"{info['id']}.*"))
            cands = [c for c in cands if c.suffix not in (".part", ".json")]
            path = cands[0]
        try:
            info = yt_dlp.YoutubeDL.sanitize_info(info)
        except Exception:
            info = {k: v for k, v in info.items() if isinstance(v, (str, int, float, list))}
        return path, info
    subprocess.run(["yt-dlp", "-f", fmt, "--merge-output-format", "mp4", "--write-info-json",
                    "-o", outtmpl, src], check=True)
    cands = [c for c in sorted(cache_dir.iterdir(), key=os.path.getmtime)
             if c.suffix in (".mp4", ".mkv", ".webm")]
    info = None
    ij = cands[-1].with_suffix(".info.json")
    if ij.exists():
        info = json.loads(ij.read_text(encoding="utf-8"))
    return cands[-1], info


def fetch_info(url: str):
    """video metadata only (no download) via yt-dlp; None if unavailable"""
    try:
        import yt_dlp
        with yt_dlp.YoutubeDL({"quiet": True, "skip_download": True}) as ydl:
            return yt_dlp.YoutubeDL.sanitize_info(ydl.extract_info(url, download=False))
    except Exception as e:
        print(f"[meta] could not fetch metadata: {e}", file=sys.stderr)
        return None


# --------------------------------------------------------------------------- #
# geometry helpers
# --------------------------------------------------------------------------- #
def angle_at(a, b, c) -> float:
    """interior angle ABC in degrees"""
    # Build the two rays BA and BC, then use the normalized dot-product formula.
    v1, v2 = np.asarray(a) - b, np.asarray(c) - b
    n = np.linalg.norm(v1) * np.linalg.norm(v2)
    if n < 1e-6:
        return float("nan")
    # clip() prevents tiny floating-point errors from reaching acos outside [-1, 1].
    return math.degrees(math.acos(np.clip(np.dot(v1, v2) / n, -1, 1)))


def signed_angle_to_ski(body_vec, ski_dir) -> float:
    """
    Angle (deg) between body vector and ski axis.  ski_dir is an axis (sign
    free); it is oriented to point the same way as the body.  Positive when the
    body is rotated from the ski towards image-'up' (= body above the skis, the
    normal flight position).
    """
    u = np.asarray(ski_dir, float)
    u /= np.linalg.norm(u)
    b = np.asarray(body_vec, float)
    # A detected line has no natural start/end.  Flip the ski axis so it points generally
    # in the same direction as the ankle-to-shoulder body vector.
    if np.dot(u, b) < 0:
        u = -u
    # atan2(cross, dot) is numerically stable even for angles near 0 or 180 degrees.
    cross = u[0] * b[1] - u[1] * b[0]
    ang = math.degrees(math.atan2(abs(cross), np.dot(u, b)))
    n = np.array([-u[1], u[0]])                # a normal of the ski
    if n[1] > 0:                               # make it point up (image y down)
        n = -n
    return ang if np.dot(b, n) >= 0 else -ang


def point_line_dist(p, p0, d):
    """distance from point p to infinite line through p0 with unit dir d"""
    v = np.asarray(p) - p0
    return abs(v[0] * d[1] - v[1] * d[0])


# --------------------------------------------------------------------------- #
# pose
# --------------------------------------------------------------------------- #
LM = dict(nose=0, l_sh=11, r_sh=12, l_el=13, r_el=14, l_wr=15, r_wr=16,
          l_hip=23, r_hip=24, l_kn=25, r_kn=26, l_an=27, r_an=28,
          l_heel=29, r_heel=30, l_toe=31, r_toe=32)
SKELETON = [(11, 12), (11, 13), (13, 15), (12, 14), (14, 16), (11, 23), (12, 24),
            (23, 24), (23, 25), (25, 27), (24, 26), (26, 28), (27, 29), (29, 31),
            (27, 31), (28, 30), (30, 32), (28, 32)]


class PoseEstimator:
    """Locate the intended athlete and run MediaPipe Pose on the best candidate.

    PoseLandmarker estimates the 33 body landmarks but is not an identity tracker.  The
    ObjectDetector supplies person boxes, while previous-frame continuity and an optional
    broadcast guide decide which person is the ski jumper.  This separation is important in
    frames containing officials, spectators, or a large on-screen athlete portrait.
    """

    def __init__(self, model_dir: Path, heavy=True, use_detector=True):
        import mediapipe as mp
        from mediapipe.tasks import python as mpt
        from mediapipe.tasks.python import vision
        self.mp = mp
        # PoseLandmarker returns joints for one crop; ObjectDetector first tells us which
        # person/crop to use when several people are visible.
        mpath = ensure_model("pose_heavy" if heavy else "pose_full", model_dir)
        self.pose = vision.PoseLandmarker.create_from_options(
            vision.PoseLandmarkerOptions(
                base_options=mpt.BaseOptions(model_asset_path=str(mpath)),
                running_mode=vision.RunningMode.IMAGE, num_poses=1,
                min_pose_detection_confidence=0.4, min_pose_presence_confidence=0.4))
        self.det = None
        if use_detector:
            dpath = ensure_model("detector", model_dir)
            self.det = vision.ObjectDetector.create_from_options(
                vision.ObjectDetectorOptions(
                    base_options=mpt.BaseOptions(model_asset_path=str(dpath)),
                    running_mode=vision.RunningMode.IMAGE, max_results=5,
                    score_threshold=0.25, category_allowlist=["person"]))

    def close(self):
        """Release native MediaPipe resources explicitly instead of waiting for shutdown."""
        for t in (self.pose, self.det):
            if t is not None:
                try:
                    t.close()
                except Exception:
                    pass

    def _run(self, rgb):
        """Run PoseLandmarker once and convert normalized landmarks to image pixels."""
        img = self.mp.Image(image_format=self.mp.ImageFormat.SRGB,
                            data=np.ascontiguousarray(rgb))
        r = self.pose.detect(img)
        if not r.pose_landmarks:
            return None
        h, w = rgb.shape[:2]
        lms = r.pose_landmarks[0]
        pts = np.array([[l.x * w, l.y * h] for l in lms], np.float32)
        vis = np.array([min(l.visibility, l.presence) for l in lms], np.float32)
        z = np.array([l.z * w for l in lms], np.float32)          # relative depth, px
        world = None
        if r.pose_world_landmarks:
            world = np.array([[l.x, l.y, l.z] for l in r.pose_world_landmarks[0]], np.float32)
        return pts, vis, z, world

    def _run_crop(self, rgb, box, min_side=384):
        """Run pose on an expanded/upscaled subject crop, then map points to full-frame pixels."""
        H, W = rgb.shape[:2]
        x0, y0, x1, y1 = box
        cx, cy = (x0 + x1) / 2, (y0 + y1) / 2
        s = max(x1 - x0, y1 - y0) * 1.5
        s = max(s, 96)
        x0, x1 = int(max(0, cx - s / 2)), int(min(W, cx + s / 2))
        y0, y1 = int(max(0, cy - s / 2)), int(min(H, cy + s / 2))
        if x1 - x0 < 24 or y1 - y0 < 24:
            return None
        crop = rgb[y0:y1, x0:x1]
        sc = max(1.0, min_side / max(crop.shape[:2]))
        if sc > 1:
            crop = cv2.resize(crop, None, fx=sc, fy=sc, interpolation=cv2.INTER_CUBIC)
        r = self._run(crop)
        if r is None:
            return None
        pts, vis, z, world = r
        pts = pts / sc + np.array([x0, y0], np.float32)
        return pts, vis, z / sc, world

    def detect_people(self, rgb):
        """Return detector confidence and full-frame box for every visible person candidate."""
        if self.det is None:
            return []
        img = self.mp.Image(image_format=self.mp.ImageFormat.SRGB,
                            data=np.ascontiguousarray(rgb))
        out = []
        for d in self.det.detect(img).detections:
            b = d.bounding_box
            out.append((d.categories[0].score,
                        (b.origin_x, b.origin_y, b.origin_x + b.width, b.origin_y + b.height)))
        return sorted(out, reverse=True)

    @staticmethod
    def _guide_score(box, guide, shape):
        """Higher is better; -inf means that a candidate is outside the subject guide."""
        if not guide:
            return 0.0
        h, w = shape[:2]
        x0, y0, x1, y1 = box
        cx, cy = (x0 + x1) / (2 * w), (y0 + y1) / (2 * h)
        allowed = guide.get("allowed")
        if allowed and not (allowed[0] <= cx <= allowed[2] and allowed[1] <= cy <= allowed[3]):
            return -float("inf")
        for ex in guide.get("exclude", []):
            if ex[0] <= cx <= ex[2] and ex[1] <= cy <= ex[3]:
                return -float("inf")
        target = guide.get("target")
        if not target:
            return 0.0
        dist = math.hypot(cx - target[0], cy - target[1])
        return 1.0 - min(1.5, 2.0 * dist)

    @staticmethod
    def _landmark_box(pts, vis):
        """Tight box around visible pose landmarks; require enough points to trust it."""
        good = vis > 0.3
        if good.sum() < 6:
            return None
        p = pts[good]
        return (float(p[:, 0].min()), float(p[:, 1].min()),
                float(p[:, 0].max()), float(p[:, 1].max()))

    def estimate(self, rgb, prev_box=None, guide=None):
        """Select and estimate the jumper pose for one RGB frame.

        The inexpensive tracked crop is tried first.  If it is weak, detector candidates are
        ranked by pose quality, proximity to the previous box, and the optional guide.  On
        success the return value is ``(points, visibility, box, method, z, world_points)``.
        If pose fails but a person box is credible, ``last_detection`` lets analyse_frame()
        retain location-only tracking instead of inventing joints.
        """
        self.last_detection = None

        def candidate(r, method, det_score=0.0):
            # Convert one raw pose attempt into a comparable score.  Invalid or implausibly
            # discontinuous candidates return None and take no further part in selection.
            if r is None:
                return None
            pts, vis, z, world = r
            q = _pose_quality(vis)
            box = self._landmark_box(pts, vis)
            if box is None or q <= 0.35:
                return None
            gs = self._guide_score(box, guide, rgb.shape)
            if not np.isfinite(gs):
                return None
            continuity = 0.0
            if prev_box is not None:
                c0 = np.array([(prev_box[0] + prev_box[2]) / 2,
                               (prev_box[1] + prev_box[3]) / 2])
                c1 = np.array([(box[0] + box[2]) / 2, (box[1] + box[3]) / 2])
                diag = max(30.0, math.hypot(prev_box[2] - prev_box[0],
                                            prev_box[3] - prev_box[1]))
                distance = float(np.linalg.norm(c1 - c0))
                if distance > max(160.0, 3.0 * diag):
                    return None
                continuity = math.exp(-distance / diag)
            # Pose visibility is the main term.  The guide and temporal continuity keep the
            # identity stable; detector confidence is only a small tie-breaker.
            score = q + 0.45 * gs + 0.35 * continuity + 0.08 * det_score
            return score, (pts, vis, box, method, z, world)

        # Once the correct athlete is acquired, a crop is both faster and substantially
        # less likely to jump to a broadcast portrait than a fresh full-frame inference.
        if prev_box is not None:
            tracked = candidate(self._run_crop(rgb, prev_box), "track")
            if tracked is not None and tracked[0] >= 0.70:
                return tracked[1]

        # With no broadcast guide, retain the useful generic full-frame fast path.
        if not guide:
            full = candidate(self._run(rgb), "full")
            if full is not None and full[0] >= 0.55:
                return full[1]

        # If crop tracking failed, rank every detected person before running the more
        # expensive pose model on at most five of them.
        detections = []
        for det_score, box in self.detect_people(rgb):
            gs = self._guide_score(box, guide, rgb.shape)
            if np.isfinite(gs):
                detections.append((gs + 0.08 * det_score, det_score, box))
        detections.sort(reverse=True, key=lambda x: x[0])
        if detections:
            _, det_score, box = detections[0]
            # Save a box-only result in case none of the candidates yields reliable joints.
            self.last_detection = (box, float(det_score), "detector_only")

        poses = []
        for _, det_score, box in detections[:5]:
            c = candidate(self._run_crop(rgb, box), "detector", det_score)
            if c is not None:
                poses.append(c)

        # A full-frame result is still useful when it agrees with the guided region.
        if guide:
            c = candidate(self._run(rgb), "full_guided")
            if c is not None:
                poses.append(c)
        if poses:
            return max(poses, key=lambda x: x[0])[1]

        if self.last_detection is None and prev_box is not None:
            # Last resort: retain the optical-flow prediction, explicitly without a pose.
            self.last_detection = (prev_box, 0.2, "optical_flow_box")
        return None


def _pose_quality(vis):
    """Average visibility of shoulders, hips, knees and ankles: the core posture landmarks."""
    idx = [11, 12, 23, 24, 25, 26, 27, 28]
    return float(np.mean(vis[idx]))


# --------------------------------------------------------------------------- #
# ski detection
# --------------------------------------------------------------------------- #
class SkiDetector:
    """Estimate one or two ski axes from image line segments near the detected boots.

    This is deliberately geometry-based: ski logos and motion blur split a ski edge into many
    short segments, so detect() joins collinear pieces and scores lines by their relationship
    to the feet and body direction.
    """

    def __init__(self):
        self.fld = None
        # Prefer OpenCV's fast line detector when the optional ximgproc module exists.
        # The two fallbacks below keep ski detection usable with a basic OpenCV install.
        if hasattr(cv2, "ximgproc"):
            try:
                self.fld = cv2.ximgproc.createFastLineDetector(
                    length_threshold=10, distance_threshold=1.414,
                    canny_th1=30, canny_th2=80, canny_aperture_size=3, do_merge=True)
            except Exception:
                self.fld = None
        self.lsd = cv2.createLineSegmentDetector() if self.fld is None and \
            hasattr(cv2, "createLineSegmentDetector") else None

    def segments(self, gray):
        """Return raw ``[x1, y1, x2, y2]`` line segments using the best OpenCV backend."""
        if self.fld is not None:
            s = self.fld.detect(gray)
        elif self.lsd is not None:
            s = self.lsd.detect(gray)[0]
        else:
            e = cv2.Canny(gray, 40, 120)
            s = cv2.HoughLinesP(e, 1, np.pi / 360, 25, minLineLength=12, maxLineGap=4)
        if s is None:
            return np.zeros((0, 4), np.float32)
        # All detector backends are normalized to one row per pair of line endpoints.
        return s.reshape(-1, 4).astype(np.float32)

    def detect(self, frame_bgr, pts, vis, prior_rel=None):
        """
        Find the ski axes near the feet.

        1. line segments in a window around the feet (jumper's body masked out)
        2. group collinear segments into candidate lines (a ski edge is often
           broken up by logos / blur)
        3. keep lines whose extent looks like a ski: 0.5L..2.4L long, passing
           under a boot and extending past it towards the tip (+body direction)
        4. score = visible length x closeness to the boot x parallel-edge bonus
        prior_rel: ski-vs-body angle (deg) from the previous sample of the same
        shot; candidates close to it are preferred (temporal consistency).
        Returns dict (full-frame pixel coords) or None.
        """
        an = (pts[27] + pts[28]) / 2
        sh = (pts[11] + pts[12]) / 2
        # Body length is the scale reference for every threshold below.  This makes the
        # detector less sensitive to camera zoom and video resolution.
        L = float(np.linalg.norm(sh - an))
        if L < 25:
            return None
        H, W = frame_bgr.shape[:2]
        R = 1.7 * L
        x0, y0 = int(max(0, an[0] - R)), int(max(0, an[1] - R))
        x1, y1 = int(min(W, an[0] + R)), int(min(H, an[1] + R))
        roi = frame_bgr[y0:y1, x0:x1]
        if roi.shape[0] < 8 or roi.shape[1] < 8:
            return None
        sc = 1.0
        if max(roi.shape[:2]) < 480:          # upscale small ROIs so thin skis survive
            sc = 480 / max(roi.shape[:2])
            roi = cv2.resize(roi, None, fx=sc, fy=sc, interpolation=cv2.INTER_CUBIC)
        gray = cv2.cvtColor(roi, cv2.COLOR_BGR2GRAY)
        gray = cv2.createCLAHE(2.0, (8, 8)).apply(gray)
        # Convert lines found inside the resized crop back into full-frame coordinates.
        segs = self.segments(gray) / sc + np.array([x0, y0, x0, y0], np.float32)

        # ---- mask of the jumper's own body -------------------------------------
        mask = np.zeros((H, W), np.uint8)
        thick = max(3, int(0.12 * L))
        for a, b in [(23, 25), (25, 27), (24, 26), (26, 28), (11, 23), (12, 24),
                     (11, 12), (23, 24), (11, 13), (13, 15), (12, 14), (14, 16), (0, 11), (0, 12)]:
            if vis[a] > 0.2 and vis[b] > 0.2:
                cv2.line(mask, tuple(map(int, pts[a])), tuple(map(int, pts[b])), 255, thick)
        cv2.fillConvexPoly(mask, np.array([pts[11], pts[12], pts[24], pts[23]], np.int32), 255)

        body_dir = (sh - an) / L
        P, Q, D, LEN = [], [], [], []
        for xa, ya, xb, yb in segs:
            p, q = np.array([xa, ya], float), np.array([xb, yb], float)
            ln = float(np.linalg.norm(q - p))
            if ln < 0.06 * L:
                continue
            d = (q - p) / ln
            if abs(float(np.dot(d, body_dir))) < math.cos(math.radians(80)):
                continue                      # skis are never ~perpendicular to the body in flight
            n = max(4, int(ln / 3))
            ts = np.linspace(0, 1, n)
            xs = np.clip((p[0] + ts * (q[0] - p[0])).astype(int), 0, W - 1)
            ys = np.clip((p[1] + ts * (q[1] - p[1])).astype(int), 0, H - 1)
            if (mask[ys, xs] > 0).mean() > 0.5:
                continue
            if np.dot(d, body_dir) < 0:       # orient every segment tail->tip
                p, q, d = q, p, -d
            P.append(p); Q.append(q); D.append(d); LEN.append(ln)
        if not P:
            return None
        P, Q, D, LEN = map(np.array, (P, Q, D, LEN))

        # ---- group collinear segments ----------------------------------------------
        order = np.argsort(-LEN)
        used = np.zeros(len(P), bool)
        tol = max(2.5, 0.035 * L)
        lines = []
        for i in order:
            if used[i]:
                continue
            d0, p0 = D[i], P[i]
            nrm = np.array([-d0[1], d0[0]])
            cos_ok = D @ d0 > math.cos(math.radians(5))
            off_p = np.abs((P - p0) @ nrm)
            off_q = np.abs((Q - p0) @ nrm)
            # A group contains unused pieces with nearly the same direction and offset.
            members = np.where(cos_ok & (off_p < tol) & (off_q < tol) & ~used)[0]
            used[members] = True
            # Weighted PCA refits one axis through all endpoints in the group.
            pts_m = np.vstack([P[members], Q[members]])
            w = np.concatenate([LEN[members], LEN[members]])
            c = np.average(pts_m, axis=0, weights=w)
            cov = np.cov((pts_m - c).T, aweights=w) if len(pts_m) > 2 else None
            if cov is not None and np.all(np.isfinite(cov)):
                ev, evec = np.linalg.eigh(cov)
                d = evec[:, -1]
            else:
                d = d0
            if np.dot(d, body_dir) < 0:
                d = -d
            # Project pieces onto the fitted axis, then measure their union without counting
            # overlapping detections twice.
            s_int = sorted(zip(((P[members] - c) @ d).tolist(), ((Q[members] - c) @ d).tolist()))
            cover, cur_a, cur_b = 0.0, None, None      # union length along the line
            for a, b in s_int:
                a, b = min(a, b), max(a, b)
                if cur_b is None or a > cur_b:
                    if cur_b is not None:
                        cover += cur_b - cur_a
                    cur_a, cur_b = a, b
                else:
                    cur_b = max(cur_b, b)
            cover += cur_b - cur_a
            smin = min(min(a, b) for a, b in s_int)
            smax = max(max(a, b) for a, b in s_int)
            lines.append(dict(c=c, d=d, cover=cover, smin=smin, smax=smax,
                              segs=[(P[k].tolist(), Q[k].tolist()) for k in members]))

        # parallel-edge bonus: a ski is a thin band -> two close parallel lines
        for ln_ in lines:
            nrm = np.array([-ln_["d"][1], ln_["d"][0]])
            ln_["pair"] = any(
                o is not ln_ and np.dot(o["d"], ln_["d"]) > math.cos(math.radians(4))
                and 0.01 * L < abs(np.dot(o["c"] - ln_["c"], nrm)) < 0.10 * L
                for o in lines)

        feet = {"left": [pts[27], pts[29], pts[31]], "right": [pts[28], pts[30], pts[32]]}
        best = {}
        for foot, fp in feet.items():
            # Score a candidate independently for each boot; one line may support both boots.
            fc = np.mean(fp, axis=0)
            cand = []
            for k, ln_ in enumerate(lines):
                ext = ln_["smax"] - ln_["smin"]
                if ln_["cover"] < 0.35 * L or ext > 2.5 * L:
                    continue
                d, c = ln_["d"], ln_["c"]
                dist = min(point_line_dist(f, c, d) for f in fp)
                if dist > 0.35 * L:
                    continue
                s_f = float(np.dot(fc - c, d))       # boot position along the line
                if s_f < ln_["smin"] - 0.4 * L or s_f > ln_["smax"] + 0.2 * L:
                    continue                          # line does not reach the boot
                tip = ln_["smax"] - s_f               # length in front of the boot
                tail = s_f - ln_["smin"]              # length behind the boot
                if tip < 0.2 * L:
                    continue
                score = min(ln_["cover"], 2.0 * L) * math.exp(-dist / (0.12 * L)) \
                    * (1.3 if ln_["pair"] else 1.0) * (1.15 if tail > 0.15 * L else 1.0)
                if prior_rel is not None:
                    # A soft temporal prior suppresses one-frame jumps to a background edge.
                    rel = signed_angle_to_ski(sh - an, d)
                    score *= 0.35 + 0.65 * math.exp(-((rel - prior_rel) / 12.0) ** 2)
                cand.append((score, k, dist, tip, tail))
            if cand:
                score, k, dist, tip, tail = max(cand)
                best[foot] = dict(line=k, score=score / L, dist=dist / L,
                                  tip=tip / L, tail=tail / L)
        if not best:
            return None

        # Preserve per-ski geometry for drawing, then derive one representative flight axis.
        out = {"L": L, "skis": {}}
        for foot, b in best.items():
            ln_ = lines[b["line"]]
            th = math.degrees(math.atan2(ln_["d"][1], ln_["d"][0]))
            out["skis"][foot] = dict(theta=th, support=ln_["cover"] / L, score=b["score"],
                                     dist=b["dist"], tip=b["tip"], tail=b["tail"],
                                     center=ln_["c"].tolist(), segments=ln_["segs"],
                                     tail_pt=(ln_["c"] + ln_["d"] * ln_["smin"]).tolist(),
                                     tip_pt=(ln_["c"] + ln_["d"] * ln_["smax"]).tolist(),
                                     length_px=float(ln_["smax"] - ln_["smin"]))
        sk = out["skis"]
        if len(sk) == 2 and best["left"]["line"] != best["right"]["line"]:
            a, b = sk["left"]["theta"], sk["right"]["theta"]
            dv = (a - b + 180) % 360 - 180
            out["v_angle"] = abs(dv)
            # both skis found: use the bisector (the V is symmetric about the flight axis)
            theta = b + dv / 2
            support = sk["left"]["support"] + sk["right"]["support"]
            out["n_skis"] = 2
        else:
            k = max(sk, key=lambda f: sk[f]["score"])
            theta, support = sk[k]["theta"], sk[k]["support"]
            out["v_angle"] = 0.0 if len(sk) == 2 else None
            out["n_skis"] = 1
        out["theta"] = theta
        out["support"] = support
        out["tail"] = max(s["tail"] for s in sk.values())
        out["tip"] = max(s["tip"] for s in sk.values())
        out["dir"] = np.array([math.cos(math.radians(theta)), math.sin(math.radians(theta))])
        return out


# --------------------------------------------------------------------------- #
# full-body measurements
# --------------------------------------------------------------------------- #
LANDMARK_NAMES = [
    "nose", "left_eye_inner", "left_eye", "left_eye_outer", "right_eye_inner", "right_eye",
    "right_eye_outer", "left_ear", "right_ear", "mouth_left", "mouth_right",
    "left_shoulder", "right_shoulder", "left_elbow", "right_elbow", "left_wrist",
    "right_wrist", "left_pinky", "right_pinky", "left_index", "right_index", "left_thumb",
    "right_thumb", "left_hip", "right_hip", "left_knee", "right_knee", "left_ankle",
    "right_ankle", "left_heel", "right_heel", "left_foot_index", "right_foot_index"]
N = {n: i for i, n in enumerate(LANDMARK_NAMES)}

# segment mass fractions and CoM position (fraction from proximal end), de Leva (1996),
# male values; head CoM approximated by the centre of ears/nose.  Skis/boots not included.
DE_LEVA = [  # (name, proximal, distal, mass, com_frac)
    ("trunk", "mid_shoulder", "mid_hip", 0.4346, 0.45),
    ("upper_arm_l", "left_shoulder", "left_elbow", 0.0271, 0.5772),
    ("upper_arm_r", "right_shoulder", "right_elbow", 0.0271, 0.5772),
    ("forearm_l", "left_elbow", "left_wrist", 0.0162, 0.4574),
    ("forearm_r", "right_elbow", "right_wrist", 0.0162, 0.4574),
    ("hand_l", "left_wrist", "left_index", 0.0061, 0.5),
    ("hand_r", "right_wrist", "right_index", 0.0061, 0.5),
    ("thigh_l", "left_hip", "left_knee", 0.1416, 0.4095),
    ("thigh_r", "right_hip", "right_knee", 0.1416, 0.4095),
    ("shank_l", "left_knee", "left_ankle", 0.0433, 0.4459),
    ("shank_r", "right_knee", "right_ankle", 0.0433, 0.4459),
    ("foot_l", "left_heel", "left_foot_index", 0.0137, 0.4415),
    ("foot_r", "right_heel", "right_foot_index", 0.0137, 0.4415),
]
HEAD_MASS = 0.0694

# joint angle definitions: name -> (a, vertex, c)   (interior angle, 180 = straight)
JOINTS = {
    "left_elbow": ("left_shoulder", "left_elbow", "left_wrist"),
    "right_elbow": ("right_shoulder", "right_elbow", "right_wrist"),
    "left_shoulder": ("left_elbow", "left_shoulder", "left_hip"),     # arm-trunk angle
    "right_shoulder": ("right_elbow", "right_shoulder", "right_hip"),
    "left_wrist": ("left_elbow", "left_wrist", "left_index"),
    "right_wrist": ("right_elbow", "right_wrist", "right_index"),
    "left_hip": ("left_shoulder", "left_hip", "left_knee"),
    "right_hip": ("right_shoulder", "right_hip", "right_knee"),
    "left_knee": ("left_hip", "left_knee", "left_ankle"),
    "right_knee": ("right_hip", "right_knee", "right_ankle"),
    "left_ankle": ("left_knee", "left_ankle", "left_foot_index"),     # shank-foot angle
    "right_ankle": ("right_knee", "right_ankle", "right_foot_index"),
    "neck": ("head_center", "mid_shoulder", "mid_hip"),               # head-trunk angle
}

# body segments (proximal -> distal) for inclination / relative-to-ski angles
SEGMENTS = {
    "body_line": ("mid_ankle", "mid_shoulder"),
    "leg_line": ("mid_ankle", "mid_hip"),
    "trunk": ("mid_hip", "mid_shoulder"),
    "head": ("mid_shoulder", "head_center"),
    "upper_arm_l": ("left_shoulder", "left_elbow"),
    "upper_arm_r": ("right_shoulder", "right_elbow"),
    "forearm_l": ("left_elbow", "left_wrist"),
    "forearm_r": ("right_elbow", "right_wrist"),
    "thigh_l": ("left_hip", "left_knee"),
    "thigh_r": ("right_hip", "right_knee"),
    "shank_l": ("left_knee", "left_ankle"),
    "shank_r": ("right_knee", "right_ankle"),
    "foot_l": ("left_heel", "left_foot_index"),
    "foot_r": ("right_heel", "right_foot_index"),
}


def _named_points(P, V=None):
    """dict name -> point (2-D or 3-D) incl. derived mid points; visibility dict"""
    d = {n: np.asarray(P[i], float) for n, i in N.items()}
    v = {n: (float(V[i]) if V is not None else 1.0) for n, i in N.items()}

    def mid(name, a, b):
        # A midpoint is considered only as reliable as its less-visible endpoint.
        d[name] = (d[a] + d[b]) / 2
        v[name] = min(v[a], v[b])
    mid("mid_shoulder", "left_shoulder", "right_shoulder")
    mid("mid_hip", "left_hip", "right_hip")
    mid("mid_ankle", "left_ankle", "right_ankle")
    mid("mid_ear", "left_ear", "right_ear")
    d["head_center"] = (d["left_ear"] + d["right_ear"] + d["nose"]) / 3
    v["head_center"] = max(v["left_ear"], v["right_ear"], v["nose"])
    return d, v


def _incl2d(p, q):
    """inclination of p->q vs image horizontal, deg, y up, (-180, 180]"""
    return math.degrees(math.atan2(-(q[1] - p[1]), q[0] - p[0]))


def _angle3(a, b, c):
    """Interior angle ABC for either 2-D or 3-D coordinate arrays."""
    v1, v2 = a - b, c - b
    n = np.linalg.norm(v1) * np.linalg.norm(v2)
    return float("nan") if n < 1e-9 else math.degrees(math.acos(np.clip(np.dot(v1, v2) / n, -1, 1)))


def _vec_angle(u, v):
    """Smallest unsigned angle between two vectors."""
    n = np.linalg.norm(u) * np.linalg.norm(v)
    return float("nan") if n < 1e-9 else math.degrees(math.acos(np.clip(np.dot(u, v) / n, -1, 1)))


def _r(x, nd=1):
    """Round a finite scalar for compact output, otherwise return None."""
    if x is None:
        return None
    try:
        if not np.isfinite(x):
            return None
    except TypeError:
        return x
    return round(float(x), nd)


def center_of_mass(d):
    """Approximate body centre of mass from named joints and de Leva mass fractions."""
    tot, acc = 0.0, np.zeros_like(d["mid_hip"])
    for _, a, b, m, f in DE_LEVA:
        # Locate each segment's own CoM between its proximal and distal joints, then
        # add it to the whole-body position with that segment's mass as its weight.
        acc += m * (d[a] + f * (d[b] - d[a]))
        tot += m
    acc += HEAD_MASS * d["head_center"]
    tot += HEAD_MASS
    return acc / tot


def body_measures(pts, vis, z, world, ski, frame_shape, min_vis=0.2):
    """Build the detailed measurement groups for one successful pose.

    `pts` are image pixels and therefore camera/view dependent.  `world` is MediaPipe's
    monocular 3-D estimate: useful for approximate view-independent joint angles, but not a
    calibrated position on the hill.  Distance-like 2-D values are divided by body length so
    they remain comparable when the camera zoom changes.
    """
    H, W = frame_shape[:2]
    d, v = _named_points(pts, vis)
    # Mid-ankle to mid-shoulder is used as a simple, repeatable image-scale reference.
    L = float(np.linalg.norm(d["mid_shoulder"] - d["mid_ankle"])) or 1.0
    out = {}

    # --- raw keypoints --------------------------------------------------------------
    out["keypoints_2d"] = {n: [_r(pts[i][0]), _r(pts[i][1]), _r(z[i]) if z is not None else None,
                              _r(vis[i], 3)] for n, i in N.items()}
    if world is not None:
        out["keypoints_3d"] = {n: [_r(world[i][0], 3), _r(world[i][1], 3), _r(world[i][2], 3)]
                               for n, i in N.items()}
    out["derived_points_2d"] = {k: [_r(d[k][0]), _r(d[k][1])] for k in
                                ("mid_shoulder", "mid_hip", "mid_ankle", "head_center")}
    com = center_of_mass(d)
    out["derived_points_2d"]["center_of_mass"] = [_r(com[0]), _r(com[1])]
    good = vis > 0.3
    # Ignore very uncertain landmarks when finding the athlete's visible bounding box.
    p = pts[good] if good.sum() >= 3 else pts
    out["bbox"] = [_r(p[:, 0].min()), _r(p[:, 1].min()), _r(p[:, 0].max()), _r(p[:, 1].max())]
    out["body_length_px"] = _r(L)
    out["body_height_frac"] = _r((p[:, 1].max() - p[:, 1].min()) / H, 3)

    # --- joint angles -----------------------------------------------------------------
    ja = {}
    for name, (a, b, c) in JOINTS.items():
        # A 2-D angle is withheld if any of its three required landmarks is unreliable.
        ok = min(v[a], v[b], v[c]) >= min_vis
        ja[name] = _r(_angle3(d[a], d[b], d[c])) if ok else None
    out["joint_angles_2d"] = ja
    if world is not None:
        # MediaPipe world landmarks are estimated 3-D coordinates.  They reduce projection
        # effects, but the distances should still be treated as approximate rather than surveyed.
        w, _ = _named_points(world)
        out["joint_angles_3d"] = {name: _r(_angle3(w[a], w[b], w[c]))
                                  for name, (a, b, c) in JOINTS.items()}
        thl, thr = w["left_knee"] - w["left_hip"], w["right_knee"] - w["right_hip"]
        ual, uar = w["left_elbow"] - w["left_shoulder"], w["right_elbow"] - w["right_shoulder"]
        trunk = w["mid_shoulder"] - w["mid_hip"]
        sh_line, hip_line = w["right_shoulder"] - w["left_shoulder"], w["right_hip"] - w["left_hip"]
        # twist between shoulder and hip lines, measured perpendicular to the trunk axis
        tn = trunk / (np.linalg.norm(trunk) + 1e-9)
        s_p, h_p = sh_line - np.dot(sh_line, tn) * tn, hip_line - np.dot(hip_line, tn) * tn
        out["posture_3d"] = {
            "leg_spread": _r(_vec_angle(thl, thr)),                 # angle between thighs
            "arm_spread": _r(_vec_angle(ual, uar)),                 # angle between upper arms
            "trunk_twist": _r(_vec_angle(s_p, h_p)),
            "head_to_trunk": _r(_vec_angle(w["nose"] - w["mid_ear"], trunk)),
            "ankle_separation_m": _r(np.linalg.norm(w["left_ankle"] - w["right_ankle"]), 3),
            "knee_separation_m": _r(np.linalg.norm(w["left_knee"] - w["right_knee"]), 3),
            "wrist_separation_m": _r(np.linalg.norm(w["left_wrist"] - w["right_wrist"]), 3),
            "hand_to_hip_l_m": _r(np.linalg.norm(w["left_wrist"] - w["left_hip"]), 3),
            "hand_to_hip_r_m": _r(np.linalg.norm(w["right_wrist"] - w["right_hip"]), 3),
            "body_length_m": _r(np.linalg.norm(w["mid_shoulder"] - w["mid_ankle"]), 3),
            "center_of_mass_m": [_r(x, 3) for x in center_of_mass(w)],
        }

    # --- segment inclinations (image) & 2-D distances ------------------------------------
    out["segment_inclination_2d"] = {
        k: (_r(_incl2d(d[a], d[b])) if min(v[a], v[b]) >= min_vis else None)
        for k, (a, b) in SEGMENTS.items()}
    out["distances_rel_2d"] = {    # divided by body length (mid-ankle -> mid-shoulder)
        "shoulder_width": _r(np.linalg.norm(d["left_shoulder"] - d["right_shoulder"]) / L, 3),
        "hip_width": _r(np.linalg.norm(d["left_hip"] - d["right_hip"]) / L, 3),
        "ankle_separation": _r(np.linalg.norm(d["left_ankle"] - d["right_ankle"]) / L, 3),
        "knee_separation": _r(np.linalg.norm(d["left_knee"] - d["right_knee"]) / L, 3),
        "wrist_separation": _r(np.linalg.norm(d["left_wrist"] - d["right_wrist"]) / L, 3),
        "hand_to_hip_l": _r(np.linalg.norm(d["left_wrist"] - d["left_hip"]) / L, 3),
        "hand_to_hip_r": _r(np.linalg.norm(d["right_wrist"] - d["right_hip"]) / L, 3),
        "head_to_shoulder": _r(np.linalg.norm(d["head_center"] - d["mid_shoulder"]) / L, 3),
    }

    # --- everything relative to the skis ----------------------------------------------
    if ski is not None:
        u = np.asarray(ski["dir"], float)
        # Give the ski axis a stable direction: ankles -> shoulders is treated as "forward".
        if np.dot(u, d["mid_shoulder"] - d["mid_ankle"]) < 0:
            u = -u
        nrm = np.array([-u[1], u[0]])
        # The perpendicular points upward in image coordinates, so positive means above skis.
        if nrm[1] > 0:
            nrm = -nrm
        out["relative_to_ski_2d"] = {
            k: (_r(signed_angle_to_ski(d[b] - d[a], u)) if min(v[a], v[b]) >= min_vis else None)
            for k, (a, b) in SEGMENTS.items()}
        rel = com - d["mid_ankle"]
        out["center_of_mass_vs_ski"] = {
            "along_ski_from_ankles": _r(float(np.dot(rel, u)) / L, 3),   # + = towards tips
            "above_ski": _r(float(np.dot(rel, nrm)) / L, 3),
        }
    return out


def ski_geometry(ski):
    """Convert SkiDetector's NumPy-heavy internal result into JSON-friendly geometry."""
    if ski is None:
        return None
    g = {"n_skis": ski["n_skis"], "v_angle_2d": _r(ski.get("v_angle")),
         "axis_inclination_2d": None, "visible_length_rel": _r(ski["support"], 3)}
    u = ski["dir"]
    # Fold the undirected line onto a consistent left-to-right axis before reporting its angle.
    g["axis_inclination_2d"] = _r(math.degrees(math.atan2(-u[1], u[0])) if u[0] >= 0
                                  else math.degrees(math.atan2(u[1], -u[0])))
    for foot, sk in ski["skis"].items():
        g[foot] = {"tail": [_r(x) for x in sk["tail_pt"]], "tip": [_r(x) for x in sk["tip_pt"]],
                   "length_px": _r(sk["length_px"]),
                   "inclination_2d": _r(_incl2d(sk["tail_pt"], sk["tip_pt"])),
                   "visible_length_rel": _r(sk["support"], 3),
                   "tip_ahead_of_boot_rel": _r(sk["tip"], 3),
                   "tail_behind_boot_rel": _r(sk["tail"], 3)}
    return g


# --------------------------------------------------------------------------- #
# broadcast overlay text (OCR) and video metadata
# --------------------------------------------------------------------------- #
FIS_NATIONS = set("""AUT BUL CAN CHN CZE EST FIN FRA GER GBR ITA JPN KAZ KOR NOR POL ROU RUS SLO
SUI SWE TUR UKR USA SVK BLR GEO LAT LTU HUN ISL DEN NED BEL ESP AND ARG AUS BIH CRO GRE ISR
MGL NZL SRB""".split())


class OverlayReader:
    """Read on-screen graphics with RapidOCR (optional dependency).

    OCR is independent of posture tracking.  Failure or a missing OCR package only removes
    broadcast metadata; it never prevents the pose analysis from running.
    """

    def __init__(self):
        self.ocr = None
        try:
            from rapidocr_onnxruntime import RapidOCR
            self.ocr = RapidOCR()
        except Exception:
            try:
                from rapidocr import RapidOCR          # newer package name
                self.ocr = RapidOCR()
            except Exception:
                print("[ocr] rapidocr not installed -> overlay text disabled "
                      "(pip install rapidocr-onnxruntime)", file=sys.stderr)

    def read(self, frame, min_conf=0.75):
        """Return confident OCR snippets with normalized boxes for one frame."""
        # OCR returns text polygons in several API shapes depending on package version.
        # This method normalizes them all to text/confidence/a 0..1 bounding box.
        if self.ocr is None:
            return []
        H, W = frame.shape[:2]
        try:
            res = self.ocr(frame)
            res = res[0] if isinstance(res, tuple) else res
            if hasattr(res, "txts"):                      # rapidocr >= 2 result object
                res = list(zip(res.boxes, res.txts, res.scores)) if res.txts else []
        except Exception:
            return []
        out = []
        for box, txt, conf in res or []:
            if conf < min_conf or len(txt.strip()) < 2:
                continue
            b = np.asarray(box, float)
            out.append(dict(text=txt.strip(), conf=float(conf),
                            box=[_r(b[:, 0].min() / W, 3), _r(b[:, 1].min() / H, 3),
                                 _r(b[:, 0].max() / W, 3), _r(b[:, 1].max() / H, 3)]))
        return out


def _norm_txt(t):
    """Normalize OCR text for matching while keeping the original text for output."""
    return re.sub(r"\s+", "", t.upper())


def build_ocr_events(readings, ocr_step):
    """merge identical texts seen in consecutive OCR frames into events"""
    # `open_` remembers the latest occurrence of each normalized text.  Repeated readings
    # become one time interval instead of dozens of duplicate JSON entries.
    events, open_ = [], {}
    for t, items in readings:
        seen = set()
        for it in items:
            if re.fullmatch(r"[0-9:.\s]{1,6}", it["text"]) and "." not in it["text"]:
                continue                      # clocks / bare small numbers
            k = _norm_txt(it["text"])
            seen.add(k)
            e = open_.get(k)
            if e is not None and t - e["last"] <= 2.5 * ocr_step:
                e["last"] = t
                e["conf"] = max(e["conf"], it["conf"])
                if it["text"].count(" ") > e["text"].count(" "):
                    e["text"] = it["text"]    # keep the best-spaced variant
            else:
                e = dict(text=it["text"], first=t, last=t, conf=it["conf"], box=it["box"])
                open_[k] = e
                events.append(e)
    for e in events:
        e["first"], e["last"], e["conf"] = _r(e["first"], 2), _r(e["last"], 2), _r(e["conf"], 3)
    return events


def _num(s):
    """Parse broadcast decimals written with either a comma or a period."""
    return float(s.replace(",", "."))


def parse_broadcast(events):
    """Extract structured names, speeds, distances, gates and wind values from OCR events."""
    # Each regular expression targets one common broadcast graphic.  Unrecognized OCR text
    # is still preserved in ocr_events; it simply does not become a structured field here.
    info = {"athletes": [], "speed_kmh": [], "labelled_distances_m": [], "distances_m": [],
            "gate": [], "wind": [], "round": [], "records": []}
    nat_re = re.compile(r"^(?:\d{1,3}\s+)?((?:[A-ZÀ-Ž][A-Za-zÀ-ž'\-]+\s+){1,3}[A-ZÀ-Ž][A-Za-zÀ-ž'\-]+)"
                        r"\s+([A-Z]{3})$")
    for e in events:
        t = e["text"].strip()
        tu = t.upper()
        tn = _norm_txt(t)
        span = {"first": e["first"], "last": e["last"]}
        m = nat_re.match(t)
        # Athlete cards normally end with a three-letter FIS nation code.  The fallback
        # immediately below handles OCR results where all spaces disappeared.
        if m and m.group(2) in FIS_NATIONS:
            info["athletes"].append({"name": m.group(1).title(), "nation": m.group(2), **span})
        else:                                  # OCR sometimes drops the spaces
            m = re.fullmatch(r"(?:\d{1,3})?([A-ZÀ-Ž]{5,30})([A-Z]{3})", tn)
            if m and m.group(2) in FIS_NATIONS and not re.search(r"KM|POINT|ROUND", tn):
                info["athletes"].append({"name": m.group(1).title(), "nation": m.group(2),
                                         "note": "spaces lost in OCR", **span})
        m = re.match(r"NEXT[:\s]+(.+)$", tu)
        if m:
            info.setdefault("next_athlete", []).append({"text": m.group(1).strip(), **span})
        for m in re.finditer(r"(\d{2,3}[.,]\d)\s*KM\s*/?\s*H", tu):
            info["speed_kmh"].append({"value": _num(m.group(1)), **span})
        # Distance labels are kept separately from a bare result such as "254.5 m".
        for m in re.finditer(r"(TOBEAT|PB|SB|HILLRECORD|WORLDRECORD|WR|HR|HS|K|LEADER)[:\-]?"
                             r"(\d{2,3}[.,]\d)M", tn):
            info["labelled_distances_m"].append(
                {"label": m.group(1), "value": _num(m.group(2)), **span})
        m = re.fullmatch(r"(\d{2,3}[.,]\d)M", tn)
        if m:
            info["distances_m"].append({"value": _num(m.group(1)), **span})
        m = re.search(r"GATE[:\s]*([+-]?\d+(?:[.,]\d+)?)", tu)
        if m:
            info["gate"].append({"value": _num(m.group(1)), "raw": t, **span})
        m = re.search(r"WIND[:\s]*([+-]?\d+[.,]\d+)", tu)
        if m:
            info["wind"].append({"value": _num(m.group(1)), "raw": t, **span})
        m = re.search(r"(FINAL\s*ROUND|1ST\s*ROUND|2ND\s*ROUND|TRIAL\s*ROUND|QUALIFICATION|"
                      r"TEAM\s*EVENT|INDIVIDUAL)", tu)
        if m:
            info["round"].append({"value": t, **span})
        if re.search(r"(WORLD|HILL|NEW|PERSONAL|NATIONAL|TRACK)RECORD", tn):
            m = re.search(r"(\d{3}[.,]\d)", tu)
            info["records"].append({"text": t, "value_m": _num(m.group(1)) if m else None, **span})
    # Collapse repeated cards for the same athlete into one first/last-seen interval.
    ath = {}
    for a in sorted(info["athletes"], key=lambda x: -x["name"].count(" ")):
        k = (a["name"].replace(" ", "").lower(), a["nation"])
        if k in ath:
            ath[k]["first"] = min(ath[k]["first"], a["first"])
            ath[k]["last"] = max(ath[k]["last"], a["last"])
            ath[k]["n_seen"] += 1
        else:
            ath[k] = {**a, "n_seen": 1}
            ath[k].pop("note", None) if " " in a["name"] else None
    info["athletes"] = sorted(ath.values(), key=lambda a: a["first"])
    return info


def video_metadata_from_info(info: dict | None, path: Path) -> dict:
    """Keep a small stable subset of yt-dlp metadata, or local-file facts as fallback."""
    md = {"file": str(path)}
    try:
        md["file_size_bytes"] = path.stat().st_size
    except OSError:
        pass
    if info:
        for k in ("id", "title", "uploader", "channel", "upload_date", "duration",
                  "webpage_url", "view_count", "like_count", "categories", "tags",
                  "description"):
            if info.get(k) is not None:
                md[k] = info[k]
        if isinstance(md.get("description"), str) and len(md["description"]) > 3000:
            md["description"] = md["description"][:3000] + " ..."
        if info.get("chapters"):
            md["chapters"] = [{"start": c.get("start_time"), "end": c.get("end_time"),
                               "title": c.get("title")} for c in info["chapters"]]
    elif shutil.which("ffprobe"):
        try:
            j = json.loads(subprocess.run(
                ["ffprobe", "-v", "error", "-show_entries", "format_tags:stream=codec_name",
                 "-of", "json", str(path)], capture_output=True, text=True).stdout)
            md["container_tags"] = j.get("format", {}).get("tags", {})
            md["codecs"] = [s.get("codec_name") for s in j.get("streams", [])]
        except Exception:
            pass
    return md


def camera_shift(prev_gray, gray, scale):
    """global translation between two consecutive samples (phase correlation), full-res px"""
    if prev_gray is None:
        return None
    # The Hanning window reduces edge artefacts before phase correlation estimates the
    # frame-wide camera translation.
    win = cv2.createHanningWindow(gray.shape[::-1], cv2.CV_32F)
    (dx, dy), resp = cv2.phaseCorrelate(prev_gray, gray, win)
    if resp < 0.05:
        return None
    return [_r(dx * scale), _r(dy * scale), _r(resp, 3)]


def optical_flow_box(prev_gray, gray, box):
    """Propagate a subject box across one sampled frame using robust sparse optical flow."""
    if prev_gray is None or gray is None or box is None:
        return None
    h, w = prev_gray.shape[:2]
    x0, y0, x1, y1 = box
    bw, bh = x1 - x0, y1 - y0
    pad = max(4.0, 0.25 * max(bw, bh))
    xa, ya = max(0, int(x0 - pad)), max(0, int(y0 - pad))
    xb, yb = min(w, int(x1 + pad)), min(h, int(y1 + pad))
    if xb - xa < 6 or yb - ya < 6:
        return None
    # Only choose trackable corners near the previous athlete box; background points from the
    # rest of the frame would mostly describe camera motion instead of athlete motion.
    mask = np.zeros_like(prev_gray, np.uint8)
    mask[ya:yb, xa:xb] = 255
    p0 = cv2.goodFeaturesToTrack(prev_gray, mask=mask, maxCorners=50,
                                 qualityLevel=0.01, minDistance=3, blockSize=5)
    if p0 is None or len(p0) < 3:
        return None
    # Lucas-Kanade estimates where each selected corner moved in the new frame.
    p1, status, err = cv2.calcOpticalFlowPyrLK(
        prev_gray, gray, p0, None, winSize=(31, 31), maxLevel=3,
        criteria=(cv2.TERM_CRITERIA_EPS | cv2.TERM_CRITERIA_COUNT, 30, .01))
    if p1 is None:
        return None
    ok = status.reshape(-1).astype(bool)
    if err is not None:
        ok &= err.reshape(-1) < 35
    if ok.sum() < 3:
        return None
    delta = p1.reshape(-1, 2)[ok] - p0.reshape(-1, 2)[ok]
    # Median displacement is robust to a few points that accidentally lock onto snow,
    # spectators, or moving skis.  A second median removes large residual outliers.
    med = np.median(delta, axis=0)
    residual = np.linalg.norm(delta - med, axis=1)
    med = np.median(delta[residual <= max(2.0, np.median(residual) * 2.5)], axis=0)
    if not np.all(np.isfinite(med)) or np.linalg.norm(med) > max(180.0, 4 * max(bw, bh)):
        return None
    dx, dy = map(float, med)
    # Move the old box by the estimated displacement, clipping it to the image boundaries.
    return (max(0.0, x0 + dx), max(0.0, y0 + dy),
            min(float(w - 1), x1 + dx), min(float(h - 1), y1 + dy))


# --------------------------------------------------------------------------- #
# per-frame analysis
# --------------------------------------------------------------------------- #
@dataclass
class Sample:
    """Mutable internal result for one video timestamp.

    Availability is intentionally split into `subject_ok`, `pose_ok`, and `ski_ok`.  A distant
    athlete can therefore keep a trustworthy location box without pretending that joints or
    ski angles were measurable.  Underscore-prefixed members store processing-only arrays.
    """

    t: float
    frame: int
    shot: int
    source_pass: str | None = None
    phase: str | None = None
    jump_phase: float | None = None
    canonical_time: float | None = None
    subject_ok: bool = False
    subject_confidence: float = 0.0
    pose_ok: bool = False
    ski_ok: bool = False
    angle: float | None = None           # body line (ankle->shoulder) vs ski
    angle_leg: float | None = None       # ankle->hip vs ski
    angle_torso: float | None = None     # hip->shoulder vs ski
    n_skis: int | None = None
    leg_vis: float | None = None
    strong: bool = False
    knee: float | None = None
    hip: float | None = None
    shoulder: float | None = None
    elbow: float | None = None
    body_incl: float | None = None       # body line vs image horizontal
    ski_incl: float | None = None
    ski_support: float | None = None
    v_angle: float | None = None
    view: str | None = None
    width_ratio: float | None = None
    pose_q: float | None = None
    airborne_raw: bool = False
    airborne: bool = False
    segment: int | None = None
    confidence: float = 0.0
    method: str | None = None
    cam_motion: object = None            # global image shift vs previous sample [dx, dy] px
    _pts: object = field(default=None, repr=False)
    _vis: object = field(default=None, repr=False)
    _z: object = field(default=None, repr=False)
    _world: object = field(default=None, repr=False)
    _box: object = field(default=None, repr=False)
    _ski: object = field(default=None, repr=False)


def classify_view(pts, L):
    """Estimate side/oblique/frontal view from projected shoulder/hip width vs body length."""
    sh_w = float(np.linalg.norm(pts[11] - pts[12]))
    hip_w = float(np.linalg.norm(pts[23] - pts[24]))
    torso = float(np.linalg.norm((pts[11] + pts[12]) / 2 - (pts[23] + pts[24]) / 2))
    r = (sh_w + hip_w) / 2 / max(torso, 1e-3)
    if r < 0.45:
        return "side", r
    if r < 0.8:
        return "oblique", r
    return "frontal", r


def analyse_frame(frame, t, fidx, shot, pose_est, ski_det, prev_box, prior_rel=None,
                  guide=None):
    """Run the complete spatial analysis for one sampled frame.

    The function first creates a Sample with timing/profile labels, then adds subject/pose
    tracking.  If pose is available it computes the main joints, asks SkiDetector for the ski
    axes, derives body-to-ski angles, classifies the view, and sets a preliminary airborne flag.
    Temporal decisions are deliberately left to postprocess(), which can see neighbouring
    frames.
    """
    s = Sample(t=round(t, 3), frame=fidx, shot=shot,
               source_pass=guide.get("pass") if guide else None,
               phase=guide.get("phase") if guide else None,
               jump_phase=guide.get("jump_phase") if guide else None,
               canonical_time=guide.get("canonical_time") if guide else None)
    rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)

    # MediaPipe uses RGB.  PoseEstimator also decides which visible person is the jumper.
    r = pose_est.estimate(rgb, prev_box, guide)
    if r is None:
        # A detector/optical-flow box is still valuable for following a tiny distant jumper,
        # but pose_ok remains False so later code cannot mistake it for measured joints.
        fallback = getattr(pose_est, "last_detection", None)
        if fallback is not None:
            box, conf, method = fallback
            s.subject_ok, s.subject_confidence = True, round(float(conf), 3)
            s.method, s._box = method, box
            return s, box
        return s, None
    pts, vis, box, method, z, world = r
    s.subject_ok, s.pose_ok, s.method, s._pts = True, True, method, pts
    s.subject_confidence = round(_pose_quality(vis), 3)
    s._vis, s._z, s._world, s._box = vis, z, world, box
    s.pose_q = round(_pose_quality(vis), 3)
    s.leg_vis = round(float(max(vis[27], vis[28])), 3)

    # Midpoints make the measurement less sensitive to which left/right side is clearer.
    an = (pts[27] + pts[28]) / 2
    sh = (pts[11] + pts[12]) / 2
    hp = (pts[23] + pts[24]) / 2
    # Headline joint values are the mean of left and right interior angles.
    kn = [angle_at(pts[23], pts[25], pts[27]), angle_at(pts[24], pts[26], pts[28])]
    s.knee = round(float(np.nanmean(kn)), 1)
    s.hip = round(float(np.nanmean([angle_at(pts[11], pts[23], pts[25]),
                                    angle_at(pts[12], pts[24], pts[26])])), 1)
    s.shoulder = round(float(np.nanmean([angle_at(pts[13], pts[11], pts[23]),
                                         angle_at(pts[14], pts[12], pts[24])])), 1)
    s.elbow = round(float(np.nanmean([angle_at(pts[11], pts[13], pts[15]),
                                      angle_at(pts[12], pts[14], pts[16])])), 1)
    # `body` is the main ankle-to-shoulder axis used for the body-to-ski angle.
    body = sh - an
    L = float(np.linalg.norm(body))
    s.body_incl = round(math.degrees(math.atan2(-body[1], abs(body[0]) + 1e-9)), 1)
    s.view, wr = classify_view(pts, L)
    s.width_ratio = round(wr, 3)

    # Ski detection depends on the pose because it searches around the boots and masks limbs.
    ski = ski_det.detect(frame, pts, vis, prior_rel)
    if ski is not None:
        s.ski_ok, s._ski = True, ski
        s.ski_support = round(ski["support"], 3)
        s.n_skis = ski["n_skis"]
        s.v_angle = None if ski["v_angle"] is None else round(ski["v_angle"], 1)
        d = ski["dir"]
        s.ski_incl = round(math.degrees(math.atan2(-d[1] if d[0] >= 0 else d[1], abs(d[0]))), 1)
        s.angle = round(signed_angle_to_ski(body, d), 2)
        s.angle_leg = round(signed_angle_to_ski(hp - an, d), 2)
        s.angle_torso = round(signed_angle_to_ski(sh - hp, d), 2)
        v = s.v_angle or 0.0
        # The body-width heuristic is refined by ski V: a wide V is usually a front/rear view.
        if s.n_skis == 2 and v >= 22 or wr >= 0.8:
            s.view = "frontal"                  # wide V / wide body: front or rear view
        elif v >= 12 or wr >= 0.45:
            s.view = "oblique"
        else:
            s.view = "side"
        # Angle confidence combines how well the body and skis were observed.  Frontal views
        # receive a low value because the projected 2-D body-to-ski angle is not meaningful.
        conf = min(1.0, ski["support"] / 1.0) * min(1.0, s.pose_q / 0.8)
        conf *= {"side": 1.0, "oblique": 0.6, "frontal": 0.1}[s.view]
        s.confidence = round(conf, 3)
        # This is only a preliminary single-frame airborne guess.  postprocess() later demands
        # temporal duration and repeated strong evidence before accepting a flight segment.
        extended = s.knee > 140 and s.hip > 115
        big_enough = L >= 40
        if s.view == "frontal":
            s.airborne_raw = bool(extended and big_enough and s.n_skis == 2 and v >= 20)
        else:
            s.airborne_raw = bool(extended and big_enough and ski["tip"] > 0.3
                                  and -15 < s.angle < 60 and abs(s.body_incl) < 65)
        # a "strong" sample: legs clearly visible and a long ski found
        s.strong = bool(s.airborne_raw and s.leg_vis >= 0.5 and
                        (ski["support"] >= 1.2 or (s.view == "frontal" and v >= 20)))
    return s, box


# --------------------------------------------------------------------------- #
# temporal post-processing
# --------------------------------------------------------------------------- #
def postprocess(samples, step, min_len=0.6, max_gap=0.35, merge_gap=1.2):
    """Turn noisy per-frame airborne guesses and angles into a stable time series.

    Processing order: fill very short gaps, remove short/weak apparent flights, merge pieces
    separated by a camera cut, reject unsupported angle jumps, then compute a local median.
    The returned ``(start_index, end_index)`` pairs index the original `samples` list.
    """
    n = len(samples)
    raw = np.array([s.airborne_raw for s in samples])
    shots = np.array([s.shot for s in samples])
    # close small gaps and drop short blips, within shots
    gap = int(round(max_gap / step))
    air = raw.copy()
    i = 0
    # Scan each consecutive False run.  If it is a short hole between True samples in the
    # same camera shot, fill it (pose/ski detection commonly misses an isolated frame).
    while i < n:
        if not air[i]:
            j = i
            while j < n and not air[j] and shots[j] == shots[i]:
                j += 1
            if 0 < i and j < n and j - i <= gap and air[i - 1] and air[j] \
                    and shots[i - 1] == shots[j]:
                air[i:j] = True
            i = max(j, i + 1)
        else:
            i += 1
    seg_id, segments = 0, []
    i = 0
    minn = int(round(min_len / step))
    # Convert consecutive True runs into half-open [start, end) index ranges.
    while i < n:
        if air[i]:
            j = i
            while j < n and air[j] and shots[j] == shots[i]:
                j += 1
            if j - i >= minn:
                segments.append((i, j))
            else:
                air[i:j] = False
            i = j
        else:
            i += 1
    # drop segments without enough clear evidence (pose hallucinations in
    # crowd shots, logo transitions ...)
    kept = []
    for a, b in segments:
        n_strong = sum(samples[i].strong for i in range(a, b))
        if n_strong >= max(3, 0.3 * (b - a)):
            kept.append((a, b))
        else:
            air[a:b] = False
    segments = kept
    # merge consecutive segments separated only by a cut (same jump, new camera)
    merged = []
    mgap = int(round(merge_gap / step))
    for a, b in segments:
        prev_b = merged[-1][1] if merged else None
        same_pass = bool(merged and
                         samples[merged[-1][0]].source_pass == samples[a].source_pass)
        time_gap = samples[a].t - samples[prev_b - 1].t - step if merged else float("inf")
        if merged and same_pass and a - prev_b <= mgap and time_gap <= merge_gap + 1e-6:
            merged[-1] = (merged[-1][0], b)
        else:
            merged.append((a, b))
    for k, (a, b) in enumerate(merged):
        for i in range(a, b):
            samples[i].airborne = bool(air[i])
            samples[i].segment = k
    # Outlier rejection + light smoothing happen inside a segment and camera shot so a real
    # viewpoint change is not misinterpreted as a bad angle.
    for a, b in merged:
        idx = [i for i in range(a, b)]
        for i in idx:
            s = samples[i]
            s.__dict__["angle_raw"] = s.angle
        def usable(j):
            return samples[j].__dict__.get("angle_raw") is not None and samples[j].view != "frontal"
        for i in idx:
            s = samples[i]
            if not usable(i):
                continue
            win = [samples[j].__dict__["angle_raw"] for j in range(max(a, i - 3), min(b, i + 4))
                   if j != i and usable(j) and samples[j].shot == s.shot]
            # isolated measurements (no support from neighbours) or large jumps are rejected
            if len(win) < 2 or abs(s.angle - float(np.median(win))) > 15:
                s.__dict__["outlier"] = True
                s.angle = None
        for i in idx:
            s = samples[i]
            win = [samples[j].angle for j in range(max(a, i - 1), min(b, i + 2))
                   if samples[j].angle is not None and samples[j].view != "frontal"
                   and samples[j].shot == s.shot]
            s.__dict__["angle_smooth"] = round(float(np.median(win)), 2) \
                if win and s.angle is not None else None
    return merged


# --------------------------------------------------------------------------- #
# drawing
# --------------------------------------------------------------------------- #
def draw(frame, s: Sample):
    """Draw the subject box, skeleton, skis, phase and headline angles on a debug frame."""
    img = frame.copy()
    # Cyan box = selected subject; yellow/red = pose skeleton; blue/green = ski evidence/axis.
    if s._box is not None:
        x0, y0, x1, y1 = map(int, s._box)
        cv2.rectangle(img, (x0, y0), (x1, y1), (255, 220, 0), 2)
    if s._pts is not None:
        p = s._pts
        for a, b in SKELETON:
            if s._vis[a] > .2 and s._vis[b] > .2:
                cv2.line(img, tuple(map(int, p[a])), tuple(map(int, p[b])),
                         (0, 255, 255), 2)
        for j in (11, 12, 13, 14, 15, 16, 23, 24, 25, 26, 27, 28):
            if s._vis[j] > .2:
                cv2.circle(img, tuple(map(int, p[j])), 4, (40, 40, 255), -1)
        an = (p[27] + p[28]) / 2
        sh = (p[11] + p[12]) / 2
        hp = (p[23] + p[24]) / 2
        cv2.line(img, tuple(map(int, an)), tuple(map(int, sh)), (0, 0, 255), 3)
        if s._ski is not None:
            for foot, sk in s._ski["skis"].items():
                for p0, p1 in sk["segments"]:
                    cv2.line(img, tuple(map(int, p0)), tuple(map(int, p1)), (255, 120, 0), 3)
            d = s._ski["dir"]
            L = s._ski["L"]
            a0, a1 = an - d * L, an + d * L
            cv2.line(img, tuple(map(int, a0)), tuple(map(int, a1)), (0, 255, 0), 2)
        if s.hip is not None:
            cv2.putText(img, f"hip {s.hip:.0f}", tuple(map(int, hp + (8, -8))),
                        cv2.FONT_HERSHEY_SIMPLEX, .48, (255, 255, 255), 2, cv2.LINE_AA)
        if s.angle is not None and s.view != "frontal":
            cv2.putText(img, f"body-ski {s.angle:.1f}", tuple(map(int, an + (8, 18))),
                        cv2.FONT_HERSHEY_SIMPLEX, .48, (255, 255, 255), 2, cv2.LINE_AA)
    # The bottom status line is green for a measured pose, amber for location only, red if lost.
    col = (80, 230, 80) if s.pose_ok else ((0, 220, 255) if s.subject_ok else (80, 80, 255))
    state = "POSE" if s.pose_ok else ("LOCATION ONLY" if s.subject_ok else "NOT FOUND")
    phase = f"{s.source_pass or 'video'} / {s.phase or 'outside phase'}"
    txt1 = f"t={s.t:6.2f}s  {phase}  {state}  method={s.method or '-'}"
    angle = f"{s.angle:.1f}" if s.angle is not None and s.view != "frontal" else "n/a"
    txt2 = (f"body-ski={angle} deg  hip={s.hip if s.hip is not None else 'n/a'}  "
            f"knee={s.knee if s.knee is not None else 'n/a'}  "
            f"shoulder={s.shoulder if s.shoulder is not None else 'n/a'}  "
            f"view={s.view or 'n/a'}")
    cv2.rectangle(img, (0, img.shape[0] - 66), (img.shape[1], img.shape[0]), (0, 0, 0), -1)
    cv2.putText(img, txt1, (8, img.shape[0] - 39), cv2.FONT_HERSHEY_SIMPLEX,
                0.62, col, 2, cv2.LINE_AA)
    cv2.putText(img, txt2, (8, img.shape[0] - 12), cv2.FONT_HERSHEY_SIMPLEX,
                0.58, (230, 230, 230), 1, cv2.LINE_AA)
    return img


# --------------------------------------------------------------------------- #
# frame access (OpenCV, with an ffmpeg fallback for codecs OpenCV cannot decode)
# --------------------------------------------------------------------------- #
def probe_video(path: Path) -> dict:
    """Read video dimensions/timing and choose OpenCV or FFmpeg as the frame reader."""
    # A trial decode is more reliable than trusting container metadata alone.
    cap = cv2.VideoCapture(str(path))
    fps = cap.get(cv2.CAP_PROP_FPS) or 0
    nfr = int(cap.get(cv2.CAP_PROP_FRAME_COUNT) or 0)
    w, h = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH)), int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    ok, _ = cap.read()
    cap.release()
    meta = dict(fps=fps, frames=nfr, width=w, height=h, reader="opencv" if ok else "ffmpeg")
    if not ok or fps <= 0 or w == 0:
        # ffprobe supplies the same fields when the OpenCV build lacks the source codec.
        if not shutil.which("ffprobe"):
            raise RuntimeError("OpenCV cannot decode this video and ffprobe/ffmpeg "
                               "is not installed")
        out = subprocess.run(["ffprobe", "-v", "error", "-select_streams", "v:0",
                              "-show_entries", "stream=width,height,r_frame_rate,nb_frames"
                              ":format=duration", "-of", "json", str(path)],
                             capture_output=True, text=True, check=True).stdout
        j = json.loads(out)
        st = j["streams"][0]
        num, den = st["r_frame_rate"].split("/")
        fps = float(num) / float(den)
        dur = float(j["format"]["duration"])
        meta.update(fps=fps, width=int(st["width"]), height=int(st["height"]),
                    frames=int(st.get("nb_frames") or round(dur * fps)), reader="ffmpeg")
    meta["duration"] = meta["frames"] / meta["fps"]
    return meta


def iter_frames(path: Path, start: float, end: float, step: float, meta: dict):
    """Yield ``(time, frame_index, BGR frame)`` at exact `step` intervals.

    Frames between requested timestamps are decoded/grabbed but not returned, which preserves
    accurate timing without loading the complete video into memory.
    """
    fps = meta["fps"]
    times = np.arange(start, end - 1e-9, step)
    if len(times) == 0:
        return
    # Convert requested timestamps once, so both readers select identical frame numbers.
    targets = [int(round(t * fps)) for t in times]
    if meta["reader"] == "opencv":
        cap = cv2.VideoCapture(str(path))
        fidx = targets[0]
        cap.set(cv2.CAP_PROP_POS_FRAMES, fidx)
        ti = 0
        while ti < len(targets):
            # grab() advances cheaply; retrieve() decodes/copies only a requested frame.
            if not cap.grab():
                break
            if fidx < targets[ti]:
                fidx += 1
                continue
            ok, frame = cap.retrieve()
            fidx += 1
            if not ok:
                break
            yield float(times[ti]), targets[ti], frame
            ti += 1
            while ti < len(targets) and targets[ti] < fidx:
                ti += 1
        cap.release()
        return
    # FFmpeg fallback: read fixed-size raw BGR frames from stdout and keep requested ones.
    w, h = meta["width"], meta["height"]
    cmd = ["ffmpeg", "-v", "error", "-ss", f"{start:.3f}", "-i", str(path),
           "-t", f"{end - start + 1.0 / fps:.3f}", "-f", "rawvideo", "-pix_fmt", "bgr24", "-"]
    proc = subprocess.Popen(cmd, stdout=subprocess.PIPE, bufsize=w * h * 3 * 4)
    fsize = w * h * 3
    fidx = int(round(start * fps))
    ti = 0
    try:
        while ti < len(targets):
            buf = proc.stdout.read(fsize)
            if len(buf) < fsize:
                break
            if fidx >= targets[ti]:
                # copy() detaches the image from the temporary pipe buffer.
                frame = np.frombuffer(buf, np.uint8).reshape(h, w, 3).copy()
                yield float(times[ti]), targets[ti], frame
                ti += 1
                while ti < len(targets) and targets[ti] <= fidx:
                    ti += 1
            fidx += 1
    finally:
        proc.stdout.close()
        proc.kill()
        proc.wait()


# --------------------------------------------------------------------------- #
# main loop
# --------------------------------------------------------------------------- #
def analyse_video(path: Path, step=0.1, start=0.0, end=None, model_dir=Path("models"),
                  heavy=True, cut_thresh=0.5, debug_video=None, debug_scale=0.5,
                  progress=True, ocr_step=0.5, profile_name=None):
    """Coordinate frame sampling, tracking state, shot changes and optional debug rendering.

    This is the runtime heart of the program.  It owns the model instances and all state that
    crosses timestamps (`prev_box`, optical-flow image, previous ski angle, camera image).
    It returns internal Sample objects plus airborne segment indexes and video metadata;
    serialization happens later in build_json().
    """
    meta = probe_video(path)
    fps, nfr, dur = meta["fps"], meta["frames"], meta["duration"]
    end = dur if end is None else min(end, dur)
    profile = ANALYSIS_PROFILES.get(profile_name) if profile_name else None
    if profile_name and profile is None:
        raise ValueError(f"unknown analysis profile: {profile_name}")

    if profile:
        ranges = [(max(start, p["start"]), min(end, p["end"])) for p in profile["passes"]]
        ranges = [(a, b) for a, b in ranges if b > a]
    else:
        ranges = [(start, end)]
    if not ranges:
        raise ValueError("the requested time window does not overlap the analysis profile")

    def selected_frames():
        # Profiles can contain disjoint primary/replay ranges.  Iterating them independently
        # avoids spending model time on the celebration between those ranges.
        for range_index, (a, b) in enumerate(ranges):
            for t, fidx, frame in iter_frames(path, a, b, step, meta):
                yield range_index, t, fidx, frame

    pose_est = PoseEstimator(model_dir, heavy=heavy)
    ski_det = SkiDetector()
    ocr = OverlayReader() if ocr_step and ocr_step > 0 else None
    ocr_readings, next_ocr = [], ranges[0][0]
    prev_cam = None
    writer = None

    samples, prev_hist, prev_tiny, shot, prev_box, prior = [], None, None, 0, None, None
    prev_subject_gray, last_range = None, None
    for range_index, t, fidx, frame in selected_frames():
        # Never carry identity/camera state across a gap between profile passes.
        if last_range is not None and range_index != last_range:
            shot += 1
            prev_hist = prev_tiny = prev_box = prior = prev_cam = prev_subject_gray = None
            next_ocr = t
        last_range = range_index
        guide = profile_guide(profile, float(t))

        # Shot-cut detection combines colour-histogram and coarse pixel differences.  A cut
        # invalidates the old subject box because image coordinates now refer to a new camera.
        small = cv2.resize(frame, (160, 90))
        hsv = cv2.cvtColor(small, cv2.COLOR_BGR2HSV)
        hist = cv2.calcHist([hsv], [0, 1], None, [16, 8], [0, 180, 0, 256])
        cv2.normalize(hist, hist)
        tiny = cv2.cvtColor(cv2.resize(frame, (64, 36)), cv2.COLOR_BGR2GRAY).astype(np.float32)
        if prev_hist is not None:
            dh = cv2.compareHist(prev_hist, hist, cv2.HISTCMP_BHATTACHARYYA)
            dp = float(np.mean(np.abs(tiny - prev_tiny)))
            if (dh > cut_thresh and dp > 40) or dh > 0.65 or dp > 75:
                shot += 1
                prev_box, prior = None, None
                prev_subject_gray = None
        prev_hist, prev_tiny = hist, tiny

        subject_gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
        # Optical flow predicts where the last subject box moved.  Pose estimation then either
        # refines that prediction or preserves it as a clearly marked location-only result.
        predicted_box = optical_flow_box(prev_subject_gray, subject_gray, prev_box) \
            if prev_subject_gray is not None and prev_box is not None else prev_box
        s, box = analyse_frame(frame, float(t), fidx, shot, pose_est, ski_det,
                               predicted_box, prior, guide)
        prev_box = box
        prev_subject_gray = subject_gray
        # Global camera motion is descriptive output, separate from athlete optical flow.
        cam = cv2.cvtColor(cv2.resize(frame, (320, 180)), cv2.COLOR_BGR2GRAY).astype(np.float32)
        if prev_cam is not None and s.shot == samples[-1][0].shot:
            s.cam_motion = camera_shift(prev_cam, cam, frame.shape[1] / 320)
        prev_cam = cam
        # OCR is deliberately optional and sampled more slowly than body posture.
        if ocr is not None and ocr.ocr is not None and t >= next_ocr - 1e-6:
            ocr_readings.append((float(t), ocr.read(frame)))
            next_ocr = t + ocr_step
        prior = s.angle if (s.angle is not None and s.view != "frontal") else None
        samples.append((s, frame if debug_video else None))
        if progress and len(samples) % 50 == 0:
            print(f"\r[analyse] t={t:7.2f}s / {ranges[-1][1]:.1f}s",
                  end="", file=sys.stderr)
    pose_est.close()
    if progress:
        print(file=sys.stderr)
    if not samples:
        raise RuntimeError("no frames could be decoded")

    S = [s for s, _ in samples]
    segments = postprocess(S, step)

    if debug_video:
        for s, fr in samples:
            img = draw(fr, s)
            if debug_scale != 1:
                img = cv2.resize(img, None, fx=debug_scale, fy=debug_scale)
            if writer is None:
                writer = cv2.VideoWriter(str(debug_video), cv2.VideoWriter_fourcc(*"mp4v"),
                                         1.0 / step, (img.shape[1], img.shape[0]))
            writer.write(img)
        if writer:
            writer.release()
    meta["ocr_readings"] = ocr_readings
    meta["ocr_step"] = ocr_step
    meta["analysis_profile_name"] = profile_name
    meta["analysis_profile"] = profile
    meta["analysis_ranges"] = ranges
    return S, segments, meta


# --------------------------------------------------------------------------- #
# output construction and serialization
# --------------------------------------------------------------------------- #
# The functions below consume completed Sample objects.  They do not run the neural models
# or modify tracking; their job is to summarize, normalize, and serialize existing results.
def _stat(vals):
    """Return compact descriptive statistics after dropping missing/non-finite values."""
    v = np.array([x for x in vals if x is not None and np.isfinite(x)], float)
    if len(v) == 0:
        return None
    return {"n": int(len(v)), "mean": _r(v.mean(), 2), "median": _r(np.median(v), 2),
            "std": _r(v.std(), 2), "min": _r(v.min(), 2), "max": _r(v.max(), 2)}


def _get(d, *keys):
    """Safely follow nested dictionary keys; return None as soon as data is missing."""
    for k in keys:
        if d is None:
            return None
        d = d.get(k)
    return d


def _body(s, meta):
    """Compute and cache expensive detailed body measures only when output needs them."""
    if "_body" not in s.__dict__:
        s.__dict__["_body"] = body_measures(
            s._pts, s._vis, s._z, s._world, s._ski,
            (meta["height"], meta["width"])) if s.pose_ok else None
    return s.__dict__["_body"]


def _events_for_segment(S, a, b):
    """take-off / landing estimates just outside a flight segment (same camera shot)"""
    ev = {}
    sh0, sh1 = S[a].shot, S[b - 1].shot
    # Search backward for the last crouched pose, then report the following sample as takeoff.
    for j in range(a - 1, max(-1, a - 25), -1):
        if S[j].shot != sh0:
            break
        if S[j].pose_ok and S[j].knee is not None and S[j].knee < 130:
            ev["takeoff_est"] = {"time": S[j + 1].t, "note": "first sample after in-run crouch"}
            break
    # Search forward for renewed knee flexion; ankle separation is a rough telemark cue.
    for j in range(b, min(len(S), b + 25)):
        if S[j].shot != sh1:
            break
        if S[j].pose_ok and S[j].knee is not None and S[j].knee < 150:
            body = S[j].__dict__.get("_body") or {}
            sep = _get(body, "distances_rel_2d", "ankle_separation")
            ev["landing_est"] = {"time": S[j].t, "knee_angle": S[j].knee,
                                 "ankle_separation_rel": sep,
                                 "telemark_likely": bool(sep is not None and sep > 0.2)}
            break
    return ev


def _box_record(box, meta):
    """Represent a subject box in both pixels and 0..1 normalized image coordinates."""
    if box is None:
        return None
    vals = [round(float(x), 2) for x in box]
    w, h = meta["width"], meta["height"]
    norm = [round(vals[0] / w, 5), round(vals[1] / h, 5),
            round(vals[2] / w, 5), round(vals[3] / h, 5)]
    return {"xyxy_px": vals, "xyxy_normalized": norm,
            "center_px": [round((vals[0] + vals[2]) / 2, 2),
                          round((vals[1] + vals[3]) / 2, 2)],
            "center_normalized": [round((norm[0] + norm[2]) / 2, 5),
                                  round((norm[1] + norm[3]) / 2, 5)]}


def _pass_quality(S, profile):
    """Summarize location, pose and ski availability for every guided pass and phase."""
    if not profile:
        return []
    out = []
    for ps in profile["passes"]:
        ss = [s for s in S if s.source_pass == ps["name"]]
        phases = {}
        for phase in ("inrun", "takeoff", "flight", "landing", "outrun"):
            pp = [s for s in ss if s.phase == phase]
            if pp:
                phases[phase] = {
                    "n_samples": len(pp),
                    "subject_location_coverage": _r(sum(s.subject_ok for s in pp) / len(pp), 3),
                    "pose_coverage": _r(sum(s.pose_ok for s in pp) / len(pp), 3),
                    "ski_coverage": _r(sum(s.ski_ok for s in pp) / len(pp), 3),
                }
        out.append({
            "name": ps["name"], "start": ps["start"], "end": ps["end"],
            "takeoff_anchor": ps["takeoff"], "landing_anchor": ps["landing"],
            "n_samples": len(ss),
            "subject_location_coverage": _r(sum(s.subject_ok for s in ss) / len(ss), 3) if ss else 0,
            "pose_coverage": _r(sum(s.pose_ok for s in ss) / len(ss), 3) if ss else 0,
            "ski_coverage": _r(sum(s.ski_ok for s in ss) / len(ss), 3) if ss else 0,
            "phases": phases,
        })
    return out


PROPORTION_BONES = {
    "shoulder_width": (11, 12), "hip_width": (23, 24),
    "torso_left": (11, 23), "torso_right": (12, 24),
    "upper_arm_left": (11, 13), "upper_arm_right": (12, 14),
    "forearm_left": (13, 15), "forearm_right": (14, 16),
    "thigh_left": (23, 25), "thigh_right": (24, 26),
    "shank_left": (25, 27), "shank_right": (26, 28),
}

FUSION_FIELDS = {
    "body_to_ski_angle_2d": "deg", "leg_to_ski_angle_2d": "deg",
    "trunk_to_ski_angle_2d": "deg", "ski_v_angle_2d": "deg",
    "knee_angle_2d": "deg", "hip_angle_2d": "deg",
    "shoulder_angle_2d": "deg", "elbow_angle_2d": "deg",
    "knee_angle_3d": "deg", "hip_angle_3d": "deg",
    "shoulder_angle_3d": "deg", "elbow_angle_3d": "deg",
    "leg_spread_3d": "deg", "arm_spread_3d": "deg",
    "trunk_twist_3d": "deg", "head_to_trunk_3d": "deg",
    "com_along_ski": "body_lengths", "com_above_ski": "body_lengths",
}


def _weighted_median(values, weights=None):
    """Return a finite weighted median, or None when there is no usable value."""
    v = np.asarray(values, float)
    w = np.ones(len(v), float) if weights is None else np.asarray(weights, float)
    ok = np.isfinite(v) & np.isfinite(w) & (w > 0)
    if not np.any(ok):
        return None
    v, w = v[ok], w[ok]
    order = np.argsort(v)
    v, w = v[order], w[order]
    return float(v[np.searchsorted(np.cumsum(w), 0.5 * w.sum(), side="left")])


def _bone_ratios(s):
    """Return scale-free body segment lengths for one MediaPipe world pose."""
    if not s.pose_ok or s._world is None:
        return None, None
    w = np.asarray(s._world, float)
    if w.shape != (33, 3) or not np.all(np.isfinite(w)):
        return None, None
    lengths = {name: float(np.linalg.norm(w[a] - w[b]))
               for name, (a, b) in PROPORTION_BONES.items()}
    # Hip-to-ankle plus shoulder-to-hip is pose-independent and avoids guessing head/foot ends.
    leg = np.mean([lengths["thigh_left"] + lengths["shank_left"],
                   lengths["thigh_right"] + lengths["shank_right"]])
    torso = np.mean([lengths["torso_left"], lengths["torso_right"]])
    chain = float(leg + torso)
    if chain < 1e-6:
        return None, None
    return {k: v / chain for k, v in lengths.items()}, chain


def _body_proportion_model(S):
    """Learn fixed subject proportions and assign a consistency score to every pose.

    Absolute MediaPipe world scale can drift, so the validation uses segment-length ratios.
    Ratios are learned from all sufficiently visible observations of this same athlete; frames
    that require several bones to change length receive a low score during fusion.
    """
    rows = []
    for s in S:
        ratios, chain = _bone_ratios(s)
        if ratios is not None and (s.pose_q or 0) >= 0.45:
            rows.append((s, ratios, chain))
    if len(rows) < 5:
        for s in S:
            s.__dict__["proportion_consistency"] = None
        return {"n_reference_samples": len(rows), "available": False}

    prior = {}
    for name in PROPORTION_BONES:
        vals = np.asarray([r[name] for _, r, _ in rows], float)
        med = float(np.median(vals))
        # Work in log space: a 10% short and 10% long segment should be equally implausible.
        log_dev = np.abs(np.log(np.maximum(vals, 1e-9) / max(med, 1e-9)))
        sigma = max(0.035, 1.4826 * float(np.median(log_dev)))
        prior[name] = {"median_ratio": _r(med, 4), "robust_log_sigma": _r(sigma, 4),
                       "n": len(vals)}

    scores = []
    for s in S:
        ratios, _ = _bone_ratios(s)
        if ratios is None:
            score = None
        else:
            z = [abs(math.log(max(ratios[k], 1e-9) / prior[k]["median_ratio"])) /
                 prior[k]["robust_log_sigma"] for k in PROPORTION_BONES]
            # A few uncertain extremities are tolerated; broad skeleton distortion is not.
            robust_z = float(np.median(np.minimum(z, 6.0)))
            score = float(math.exp(-0.5 * (robust_z / 2.5) ** 2))
            scores.append(score)
        s.__dict__["proportion_consistency"] = _r(score, 3)

    chains = [chain for _, _, chain in rows]
    return {
        "available": True,
        "method": "median fixed-bone ratios from MediaPipe world landmarks; no photo fitting",
        "n_reference_samples": len(rows),
        "normalized_bone_ratios": prior,
        "world_kinematic_chain_m": _stat(chains),
        "consistency_score": _stat(scores),
        "interpretation": "A low score means estimated bone lengths changed implausibly; it "
                          "downweights the frame but does not alter its landmarks.",
    }


def _mean_lr(body, group, left, right):
    vals = [_get(body, group, left), _get(body, group, right)]
    vals = [float(x) for x in vals if x is not None and np.isfinite(x)]
    return float(np.mean(vals)) if vals else None


def _fusion_value(s, name):
    """Read one scalar fusion quantity from a Sample and its cached detailed body record."""
    attrs = {
        "body_to_ski_angle_2d": "angle", "leg_to_ski_angle_2d": "angle_leg",
        "trunk_to_ski_angle_2d": "angle_torso", "ski_v_angle_2d": "v_angle",
        "knee_angle_2d": "knee", "hip_angle_2d": "hip",
        "shoulder_angle_2d": "shoulder", "elbow_angle_2d": "elbow",
    }
    if name in attrs:
        value = getattr(s, attrs[name], None)
    else:
        body = s.__dict__.get("_body")
        if name == "knee_angle_3d":
            value = _mean_lr(body, "joint_angles_3d", "left_knee", "right_knee")
        elif name == "hip_angle_3d":
            value = _mean_lr(body, "joint_angles_3d", "left_hip", "right_hip")
        elif name == "shoulder_angle_3d":
            value = _mean_lr(body, "joint_angles_3d", "left_shoulder", "right_shoulder")
        elif name == "elbow_angle_3d":
            value = _mean_lr(body, "joint_angles_3d", "left_elbow", "right_elbow")
        elif name in ("leg_spread_3d", "arm_spread_3d", "trunk_twist_3d",
                      "head_to_trunk_3d"):
            value = _get(body, "posture_3d", name.removesuffix("_3d"))
        elif name == "com_along_ski":
            value = _get(body, "center_of_mass_vs_ski", "along_ski_from_ankles")
        elif name == "com_above_ski":
            value = _get(body, "center_of_mass_vs_ski", "above_ski")
        else:
            value = None
    try:
        return float(value) if value is not None and np.isfinite(value) else None
    except TypeError:
        return None


def _view_weight(s, field):
    """Weight a measurement by whether its camera view can show that quantity."""
    view = s.view
    if field in ("body_to_ski_angle_2d", "leg_to_ski_angle_2d",
                 "trunk_to_ski_angle_2d", "com_along_ski", "com_above_ski"):
        return {"side": 1.0, "oblique": 0.45, "frontal": 0.0}.get(view, 0.0)
    if field == "ski_v_angle_2d":
        return {"frontal": 1.0, "oblique": 0.45, "side": 0.08}.get(view, 0.0)
    if field.endswith("_2d"):
        return {"side": 1.0, "oblique": 0.75, "frontal": 0.45}.get(view, 0.35)
    return {"side": 0.8, "oblique": 1.0, "frontal": 0.85}.get(view, 0.7)


def _alignment_descriptor(s):
    """Pose signature used to recognize the same instant in recordings at different speeds."""
    body = s.__dict__.get("_body")
    return {
        "knee3": _mean_lr(body, "joint_angles_3d", "left_knee", "right_knee"),
        "hip3": _mean_lr(body, "joint_angles_3d", "left_hip", "right_hip"),
        "shoulder3": _mean_lr(body, "joint_angles_3d", "left_shoulder", "right_shoulder"),
        "elbow3": _mean_lr(body, "joint_angles_3d", "left_elbow", "right_elbow"),
        "leg_spread": _get(body, "posture_3d", "leg_spread"),
        "arm_spread": _get(body, "posture_3d", "arm_spread"),
        "width_ratio": s.width_ratio,
        "knee2": s.knee, "hip2": s.hip, "body_incl": s.body_incl,
    }


ALIGN_FEATURES = {
    "knee3": (12.0, 1.3), "hip3": (14.0, 1.3), "shoulder3": (18.0, 0.8),
    "elbow3": (22.0, 0.5), "leg_spread": (18.0, 0.8), "arm_spread": (22.0, 0.5),
    "width_ratio": (0.18, 1.8), "knee2": (14.0, 0.5), "hip2": (16.0, 0.5),
    "body_incl": (18.0, 0.4),
}


def _alignment_cost(a, b):
    da, db = _alignment_descriptor(a), _alignment_descriptor(b)
    total = used = 0.0
    for name, (scale, weight) in ALIGN_FEATURES.items():
        x, y = da.get(name), db.get(name)
        if x is None or y is None or not np.isfinite(x) or not np.isfinite(y):
            continue
        z = min(3.0, abs(float(x) - float(y)) / scale)
        total += weight * z * z
        used += weight
    if used < 1.0:
        return 8.0
    view_order = {"side": 0, "oblique": 1, "frontal": 2}
    vd = abs(view_order.get(a.view, 1) - view_order.get(b.view, 1))
    view_penalty = (0.0, 0.35, 1.25)[vd]
    phase_prior = 0.18 * min(4.0, (abs(a.jump_phase - b.jump_phase) / 0.12) ** 2)
    quality_penalty = 0.15 * (2.0 - (a.pose_q or 0) - (b.pose_q or 0))
    return total / used + view_penalty + phase_prior + quality_penalty


def _align_passes(primary, replay):
    """Monotonically align pose sequences with dynamic programming and a soft phase prior."""
    p = [s for s in primary if s.pose_ok]
    r = [s for s in replay if s.pose_ok]
    if len(p) < 3 or len(r) < 3:
        return [], np.array([0.0, 1.0]), np.array([0.0, 1.0]), {
            "method": "linear fallback", "n_primary_pose": len(p), "n_replay_pose": len(r)}

    n, m = len(p), len(r)
    costs = np.full((n, m), np.inf)
    for i, ps in enumerate(p):
        for j, rs in enumerate(r):
            if abs(ps.jump_phase - rs.jump_phase) <= 0.28:
                costs[i, j] = _alignment_cost(ps, rs)

    dp = np.full((n, m), np.inf)
    prev = np.full((n, m), -1, np.int32)
    for j in range(m):
        if np.isfinite(costs[0, j]):
            dp[0, j] = costs[0, j] + 0.4 * (abs(r[j].jump_phase - p[0].jump_phase) / 0.05) ** 2
    r_step = max(1e-5, float(np.median(np.diff([x.jump_phase for x in r]))))
    for i in range(1, n):
        expected = max(1.0, (p[i].jump_phase - p[i - 1].jump_phase) / r_step)
        max_jump = max(3, int(math.ceil(expected * 3.0 + 2)))
        for j in range(m):
            if not np.isfinite(costs[i, j]):
                continue
            lo = max(0, j - max_jump)
            choices = np.arange(lo, j, dtype=int)
            if not len(choices):
                continue
            dj = j - choices
            slope_penalty = 0.08 * np.abs(np.log(np.maximum(dj, 1) / expected))
            vals = dp[i - 1, choices] + slope_penalty
            k = int(np.argmin(vals))
            if np.isfinite(vals[k]):
                dp[i, j] = costs[i, j] + vals[k]
                prev[i, j] = int(choices[k])

    end_penalty = np.array([0.4 * (abs(x.jump_phase - p[-1].jump_phase) / 0.05) ** 2
                            for x in r])
    j = int(np.argmin(dp[-1] + end_penalty))
    pairs = []
    if np.isfinite(dp[-1, j]):
        for i in range(n - 1, -1, -1):
            pairs.append((p[i], r[j]))
            if i:
                j = int(prev[i, j])
                if j < 0:
                    pairs = []
                    break
        pairs.reverse()
    if not pairs:
        # This retains a useful result if an unusually sparse sequence defeats the slope limits.
        last = -1
        for ps in p:
            choices = [(abs(rs.jump_phase - ps.jump_phase), k, rs)
                       for k, rs in enumerate(r) if k > last]
            if not choices:
                break
            _, last, rs = min(choices)
            pairs.append((ps, rs))

    rx = np.array([0.0] + [b.jump_phase for _, b in pairs] + [1.0], float)
    py = np.array([0.0] + [a.jump_phase for a, _ in pairs] + [1.0], float)
    # Repeated endpoint values are removed before np.interp uses this as replay->primary clock.
    keep = np.r_[True, np.diff(rx) > 1e-8]
    rx, py = rx[keep], py[keep]
    nearest = [min(r, key=lambda x: abs(x.jump_phase - ps.jump_phase)) for ps in p]
    raw_agree = np.mean([a.view == b.view for a, b in zip(p, nearest)])
    aligned_agree = np.mean([a.view == b.view for a, b in pairs]) if pairs else 0.0
    corrections = [a.jump_phase - b.jump_phase for a, b in pairs]
    diagnostics = {
        "method": "monotonic dynamic-programming pose alignment",
        "n_primary_pose": len(p), "n_replay_pose": len(r), "n_control_pairs": len(pairs),
        "view_agreement_linear": _r(raw_agree, 3),
        "view_agreement_aligned": _r(aligned_agree, 3),
        "phase_correction": _stat([abs(x) for x in corrections]),
        "control_points": [{"primary_phase": _r(a.jump_phase, 5),
                            "replay_phase": _r(b.jump_phase, 5),
                            "primary_time": a.t, "replay_time": b.t,
                            "primary_view": a.view, "replay_view": b.view}
                           for a, b in pairs],
    }
    return pairs, rx, py, diagnostics


def _robust_smooth_curve(x, y, weights, grid, unit):
    """Fit a Huber-robust curve with a second-difference motion-smoothness penalty."""
    x, y, base = map(lambda z: np.asarray(z, float), (x, y, weights))
    grid = np.asarray(grid, float)
    n = len(grid)
    if len(x) < 4 or n < 3:
        return None
    A = np.zeros((len(x), n), float)
    for row, value in enumerate(x):
        if value <= grid[0]:
            A[row, 0] = 1.0
        elif value >= grid[-1]:
            A[row, -1] = 1.0
        else:
            k = int(np.searchsorted(grid, value) - 1)
            f = (value - grid[k]) / max(grid[k + 1] - grid[k], 1e-9)
            A[row, k], A[row, k + 1] = 1.0 - f, f
    D = np.zeros((n - 2, n), float)
    for i in range(n - 2):
        D[i, i:i + 3] = (1.0, -2.0, 1.0)
    base *= n / max(base.sum(), 1e-9)
    robust = base.copy()
    floor = 0.02 if unit == "body_lengths" else 2.0
    fit = np.zeros(n)
    for _ in range(5):
        lhs = A.T @ (robust[:, None] * A) + 8.0 * (D.T @ D) + np.eye(n) * 1e-7
        rhs = A.T @ (robust * y)
        fit = np.linalg.solve(lhs, rhs)
        residual = y - A @ fit
        centre = _weighted_median(residual, robust) or 0.0
        sigma = 1.4826 * (_weighted_median(np.abs(residual - centre), robust) or 0.0)
        cutoff = 1.5 * max(floor, sigma)
        dev = np.abs(residual - centre)
        huber = np.ones(len(dev))
        huber[dev > cutoff] = cutoff / dev[dev > cutoff]
        robust = base * huber
    return fit, y - A @ fit, robust


def _fuse_passes(S, meta, profile):
    """Align recordings and fit auditable multi-pass posture curves with uncertainty."""
    empty_diag = {"version": 2, "available": False}
    if not profile or len(profile.get("passes", [])) < 2:
        return [], empty_diag
    primary_name, replay_name = profile["passes"][0]["name"], profile["passes"][1]["name"]
    primary = sorted([s for s in S if s.source_pass == primary_name and
                      s.jump_phase is not None and 0 <= s.jump_phase <= 1], key=lambda s: s.jump_phase)
    replay = sorted([s for s in S if s.source_pass == replay_name and
                     s.jump_phase is not None and 0 <= s.jump_phase <= 1], key=lambda s: s.jump_phase)
    if not primary or not replay:
        return [], empty_diag
    for s in primary + replay:
        if s.pose_ok:
            _body(s, meta)
    proportion_model = _body_proportion_model(S)
    pairs, rx, py, alignment = _align_passes(primary, replay)

    def physical_phase(s):
        return float(s.jump_phase) if s.source_pass == primary_name else \
            float(np.interp(s.jump_phase, rx, py))

    grid = np.array([s.jump_phase for s in primary], float)
    curves, field_diag = {}, {}
    for field, unit in FUSION_FIELDS.items():
        obs = []
        for s in primary + replay:
            value = _fusion_value(s, field)
            vw = _view_weight(s, field)
            if value is None or vw <= 0 or (field == "ski_v_angle_2d" and s.n_skis != 2):
                continue
            if field in ("body_to_ski_angle_2d", "leg_to_ski_angle_2d",
                         "trunk_to_ski_angle_2d") and s.__dict__.get("outlier", False):
                continue
            q = max(0.05, float(s.pose_q or 0.0))
            prop = float(s.__dict__.get("proportion_consistency") or 0.55)
            weight = q * q * prop * vw
            if "ski" in field or field.startswith("com_"):
                weight *= min(1.0, max(0.08, float(s.ski_support or 0.0)))
            obs.append({"x": physical_phase(s), "y": value, "w": weight,
                        "source": s.source_pass})
        if len(obs) < 4:
            continue
        # Equalize recording density so the 4x slower replay contributes more detail, not 4x
        # the total vote. Its generally better quality is retained inside the per-frame weights.
        for source in (primary_name, replay_name):
            group = [o for o in obs if o["source"] == source]
            if group:
                total = sum(o["w"] for o in group)
                target = float(np.median([o["w"] for o in group]))
                for o in group:
                    o["w"] *= target / max(total, 1e-9)
        result = _robust_smooth_curve([o["x"] for o in obs], [o["y"] for o in obs],
                                      [o["w"] for o in obs], grid, unit)
        if result is None:
            continue
        fit, residual, final_w = result
        uncertainty, support = [], []
        ox = np.asarray([o["x"] for o in obs])
        for phase in grid:
            near = np.where(np.abs(ox - phase) <= 0.065)[0]
            if len(near):
                local = _weighted_median(np.abs(residual[near]), final_w[near]) or 0.0
                u = max(0.02 if unit == "body_lengths" else 1.5, 1.4826 * local)
                sources = sorted({obs[k]["source"] for k in near})
                if len(sources) == 1:
                    u *= 1.25
            else:
                u, sources = None, []
            uncertainty.append(u)
            support.append({"n": int(len(near)), "sources": sources})
        curves[field] = {"value": fit, "uncertainty": uncertainty,
                         "support": support, "unit": unit}
        field_diag[field] = {
            "unit": unit, "n_observations": len(obs),
            "observations_by_pass": {name: sum(o["source"] == name for o in obs)
                                     for name in (primary_name, replay_name)},
            "robust_residual": _stat(np.abs(residual)),
        }

    aligned_replay = [(physical_phase(s), s) for s in replay if s.pose_ok]
    timeline = []
    for i, p in enumerate(primary):
        r = min(aligned_replay, key=lambda x: abs(x[0] - p.jump_phase))[1] \
            if aligned_replay else None
        candidates = [s for s in (p, r) if s is not None and s.pose_ok]
        posture = max(candidates, key=lambda s: (s.pose_q or 0) *
                      (s.__dict__.get("proportion_consistency") or 0.55)) if candidates else None
        body = posture.__dict__.get("_body") if posture is not None else None
        reliable_angle = bool(posture and posture.angle is not None and posture.view != "frontal")
        measures = None
        if posture is not None:
            measures = {
                "body_to_ski_angle_2d": posture.angle if reliable_angle else None,
                "leg_to_ski_angle_2d": posture.angle_leg if reliable_angle else None,
                "trunk_to_ski_angle_2d": posture.angle_torso if reliable_angle else None,
                "hip_angle_2d": posture.hip, "knee_angle_2d": posture.knee,
                "shoulder_angle_2d": posture.shoulder, "elbow_angle_2d": posture.elbow,
                "view": posture.view, "joint_angles_2d": _get(body, "joint_angles_2d"),
                "joint_angles_3d": _get(body, "joint_angles_3d"),
                "posture_3d": _get(body, "posture_3d"),
                "relative_to_ski_2d": _get(body, "relative_to_ski_2d"),
                "center_of_mass_vs_ski": _get(body, "center_of_mass_vs_ski"),
            }
        # Do not turn a smooth mathematical bridge across an unobserved interval into data.
        fused = {name: (_r(record["value"][i], 3) if record["support"][i]["n"] else None)
                 for name, record in curves.items()}
        unc = {name: {"value": _r(record["uncertainty"][i], 3),
                      "unit": record["unit"], **record["support"][i]}
               for name, record in curves.items()}
        r_phase = physical_phase(r) if r is not None else None
        timeline.append({
            "canonical_primary_time": p.t, "normalized_jump_phase": p.jump_phase,
            "phase": p.phase, "primary_time": p.t, "replay_time": r.t if r else None,
            "aligned_replay_phase": _r(r_phase, 5),
            "alignment_phase_error": _r(abs(r_phase - p.jump_phase), 5) if r else None,
            "posture_source": posture.source_pass if posture else None,
            "primary_location_2d": _box_record(p._box, meta),
            "posture_pose_quality": posture.pose_q if posture else None,
            "posture_proportion_consistency": posture.__dict__.get(
                "proportion_consistency") if posture else None,
            "posture_measurements": measures,
            "fused_measurements": fused,
            "fused_uncertainty": unc,
        })
    diagnostics = {
        "version": 2, "available": bool(curves),
        "method": "nonlinear monotonic alignment + view/quality/proportion-weighted robust "
                  "smooth curves; raw measurements remain unchanged",
        "alignment": alignment,
        "body_proportion_model": proportion_model,
        "fields": field_diag,
        "limitations": [
            "Fusion is not calibrated multi-camera triangulation.",
            "Uncertainty measures cross-pass/model agreement, not error against ground truth.",
            "2-D ski-relative angles use side/oblique views; ski V uses frontal views.",
        ],
    }
    return timeline, diagnostics


def _fused_timeline(S, meta, profile):
    """Compatibility wrapper returning only the version-2 fused timeline."""
    return _fuse_passes(S, meta, profile)[0]


def build_json(src, path, S, segments, meta, step, all_frames=False, keypoints=True,
               video_info=None):
    """Convert internal analysis state into the documented, JSON-serializable result.

    Besides one record per retained timestamp, this creates aggregate flight statistics,
    camera-shot summaries, OCR/broadcast facts, profile coverage, and the fused timeline.
    Keeping this conversion separate from analyse_video() makes measurement logic independent
    of output formatting.
    """
    # Detailed body measures are computed lazily because they are much larger than the
    # headline per-frame angles and are not needed for discarded generic-video samples.
    for i, s in enumerate(S):
        if s.pose_ok and (s.airborne or all_frames or
                          any(b <= i < b + 25 or a - 25 <= i < a for a, b in segments)):
            _body(s, meta)

    # --- overlay text ----------------------------------------------------------------
    ocr_events = build_ocr_events(meta.get("ocr_readings", []), meta.get("ocr_step") or 0.5)
    broadcast = parse_broadcast(ocr_events)
    profile = meta.get("analysis_profile")
    if profile and not broadcast["athletes"]:
        subj = profile["subject"]
        broadcast["athletes"] = [{**subj, "first": profile["passes"][0]["start"],
                                  "last": profile["passes"][-1]["end"],
                                  "n_seen": 0, "source": "analysis_profile"}]
    # Fusion is computed once because it also assigns the non-destructive body-proportion
    # consistency score that is exposed with each raw sample below.
    fused_timeline, fusion_diagnostics = _fuse_passes(S, meta, profile)

    # --- flight segments: aggregate statistics over each accepted airborne interval ------
    segs = []
    for k, (a, b) in enumerate(segments):
        pts = [S[i] for i in range(a, b)]
        rel = [p for p in pts if p.angle is not None and p.view != "frontal"]
        bodies = [p.__dict__.get("_body") for p in pts]
        bodies = [x for x in bodies if x]
        t0, t1 = pts[0].t, round(pts[-1].t + step, 3)
        ctx = [e for e in ocr_events if e["last"] >= t0 - 15 and e["first"] <= t1 + 5]
        sp = [x["value"] for x in broadcast["speed_kmh"] if x["last"] >= t0 - 15 and x["first"] <= t1]
        ath = [x for x in broadcast["athletes"] if x["last"] >= t0 - 60 and x["first"] <= t1 + 30]
        segs.append(dict(
            id=k, start=t0, end=t1, duration_video_s=round(t1 - t0, 3),
            shots=sorted({p.shot for p in pts}),
            n_points=len(pts), n_angle_measured=len(rel),
            views={v: sum(p.view == v for p in pts) for v in ("side", "oblique", "frontal")},
            events=_events_for_segment(S, a, b),
            stats={
                "angle_body_ski": _stat([p.angle for p in rel]),
                "angle_leg_ski": _stat([p.angle_leg for p in rel]),
                "angle_trunk_ski": _stat([p.angle_torso for p in rel]),
                "knee_2d": _stat([p.knee for p in pts]),
                "hip_2d": _stat([p.hip for p in pts]),
                "ski_v_angle_2d_frontal_views": _stat(
                    [p.v_angle for p in pts if p.view == "frontal" and p.n_skis == 2]),
                "knee_3d": _stat([np.nanmean([_get(x, "joint_angles_3d", "left_knee") or np.nan,
                                              _get(x, "joint_angles_3d", "right_knee") or np.nan])
                                  for x in bodies]),
                "hip_3d": _stat([np.nanmean([_get(x, "joint_angles_3d", "left_hip") or np.nan,
                                             _get(x, "joint_angles_3d", "right_hip") or np.nan])
                                 for x in bodies]),
                "arm_trunk_3d": _stat([np.nanmean([
                    _get(x, "joint_angles_3d", "left_shoulder") or np.nan,
                    _get(x, "joint_angles_3d", "right_shoulder") or np.nan]) for x in bodies]),
                "leg_spread_3d": _stat([_get(x, "posture_3d", "leg_spread") for x in bodies]),
                "arm_spread_3d": _stat([_get(x, "posture_3d", "arm_spread") for x in bodies]),
                "head_to_trunk_3d": _stat([_get(x, "posture_3d", "head_to_trunk") for x in bodies]),
                "com_along_ski": _stat([_get(x, "center_of_mass_vs_ski", "along_ski_from_ankles")
                                        for x, p in zip(bodies, pts) if p.view != "frontal"]),
            },
            overlay={"speed_kmh": sp[-1] if sp else None,
                     "athletes": [{"name": x["name"], "nation": x["nation"]} for x in ath],
                     "texts": [e["text"] for e in ctx]},
        ))

    # --- shots: summarize tracking/pose coverage between detected camera cuts -------------
    shots = []
    for sh in sorted({s.shot for s in S}):
        ss = [s for s in S if s.shot == sh]
        pose = [s for s in ss if s.pose_ok]
        subject = [s for s in ss if s.subject_ok]
        hfrac = [(s._box[3] - s._box[1]) / meta["height"] for s in subject if s._box]
        cam = [math.hypot(s.cam_motion[0], s.cam_motion[1]) for s in ss if s.cam_motion]
        fa = sum(s.airborne for s in ss) / len(ss)
        fp = len(pose) / len(ss)
        fs = len(subject) / len(ss)
        mh = float(np.median(hfrac)) if hfrac else 0.0
        if fa > 0.3:
            typ = "flight"
        elif fp < 0.2:
            typ = "no_person"
        elif mh > 0.45:
            typ = "person_closeup"
        else:
            typ = "person_wide"
        shots.append(dict(id=sh, start=ss[0].t, end=round(ss[-1].t + step, 3), type=typ,
                          source_pass=ss[0].source_pass,
                          subject_fraction=_r(fs, 2), pose_fraction=_r(fp, 2),
                          airborne_fraction=_r(fa, 2),
                          median_person_height_frac=_r(mh, 3),
                          mean_camera_motion_px=_r(np.mean(cam)) if cam else None))

    # --- samples: turn each retained Sample into public JSON fields -----------------------
    data = []
    for s in S:
        if not (s.airborne or all_frames):
            continue
        reliable = s.angle is not None and s.view != "frontal"
        d = dict(time=s.t, source_pass=s.source_pass, phase=s.phase,
                 normalized_jump_phase=s.jump_phase,
                 canonical_primary_time=s.canonical_time,
                 subject_detected=s.subject_ok, pose_ok=s.pose_ok, ski_ok=s.ski_ok,
                 subject_confidence=s.subject_confidence,
                 subject_box=_box_record(s._box, meta),
                 angle=s.angle if reliable else None,
                 angle_raw=s.__dict__.get("angle_raw", s.angle),
                 outlier=bool(s.__dict__.get("outlier", False)),
                 angle_smooth=s.__dict__.get("angle_smooth"),
                 segment=s.segment, airborne=s.airborne,
                 angle_leg=s.angle_leg if reliable else None,
                 angle_torso=s.angle_torso if reliable else None, n_skis=s.n_skis,
                 body_inclination=s.body_incl, ski_inclination=s.ski_incl,
                 knee_angle=s.knee, hip_angle=s.hip,
                 shoulder_angle=s.shoulder, elbow_angle=s.elbow, view=s.view,
                 ski_v_angle_2d=s.v_angle, confidence=s.confidence,
                 proportion_consistency=s.__dict__.get("proportion_consistency"),
                 shot=s.shot, frame=s.frame, pose_method=s.method,
                 camera_motion_px=s.cam_motion)
        body = s.__dict__.get("_body")
        if body is not None:
            if not keypoints:
                body = {k: v for k, v in body.items() if not k.startswith("keypoints")}
            d["body"] = body
            d["skis"] = ski_geometry(s._ski)
        data.append(d)

    profile_record = None
    if profile:
        profile_record = {
            "name": meta.get("analysis_profile_name"),
            "subject": profile["subject"], "event": profile["event"],
            "anthropometry_reference": profile.get("anthropometry_reference"),
            "passes": profile["passes"], "timing_note": profile["timing_note"],
            "measurement_scope": "Only the two guided jump passes; crowd, celebration, and "
                                 "the static lower-left portrait are excluded.",
            "spatial_limit": "Primary-pass subject boxes are image coordinates. Hill dimensions "
                             "alone do not calibrate the moving broadcast cameras, so no metric "
                             "3-D trajectory is asserted.",
        }
    return {
        "source": src,
        "video_file": str(path),
        "video": {"fps": meta["fps"], "frames": meta["frames"], "width": meta["width"],
                  "height": meta["height"], "duration_s": round(meta["duration"], 3)},
        "video_metadata": video_metadata_from_info(video_info, Path(path)),
        "sampling_step_s": step,
        "analysis_profile": profile_record,
        "pass_quality": _pass_quality(S, profile),
        "fused_timeline": fused_timeline,
        "fusion_diagnostics": fusion_diagnostics,
        "landmark_names": LANDMARK_NAMES,
        "definitions": DEFINITIONS,
        "broadcast_info": broadcast,
        "segments": segs,
        "shots": shots,
        "ocr_events": ocr_events,
        "data": data,
    }


def add_run_comparisons(out, paths):
    """Use earlier analyses as repeatability checks without counting them as new evidence.

    A previous run of the same MediaPipe model is correlated with the current run. It therefore
    cannot move the fused estimate as though it were another camera/model, but its same-frame
    disagreement is a useful lower bound on algorithmic uncertainty.
    """
    mapping = {
        "angle": "body_to_ski_angle_2d", "angle_leg": "leg_to_ski_angle_2d",
        "angle_torso": "trunk_to_ski_angle_2d", "knee_angle": "knee_angle_2d",
        "hip_angle": "hip_angle_2d", "ski_v_angle_2d": "ski_v_angle_2d",
    }
    current = {round(float(d["time"]), 3): d for d in out.get("data", [])
               if d.get("source_pass") and d.get("pose_ok")}
    records, floors = [], {}
    for path in paths or []:
        path = Path(path)
        with open(path, encoding="utf-8") as f:
            previous = json.load(f)
        old = {round(float(d["time"]), 3): d for d in previous.get("data", [])}
        shared = sorted(set(current) & set(old))
        fields = {}
        for old_name, fused_name in mapping.items():
            pairs = []
            for t in shared:
                a, b = old[t], current[t]
                x, y = a.get(old_name), b.get(old_name)
                try:
                    if x is not None and y is not None and np.isfinite(x) and np.isfinite(y):
                        pairs.append((float(x), float(y)))
                except TypeError:
                    pass
            if not pairs:
                continue
            delta = [b - a for a, b in pairs]
            absolute = [abs(x) for x in delta]
            median_abs = float(np.median(absolute))
            floor = 1.4826 * median_abs
            floors[fused_name] = max(floors.get(fused_name, 0.0), floor)
            fields[fused_name] = {
                "n_same_timestamp": len(pairs),
                "absolute_difference": _stat(absolute),
                "current_minus_previous": _stat(delta),
                "repeatability_uncertainty_floor": _r(floor, 2),
            }
        records.append({
            "file": str(path), "same_timestamp_pose_samples": len(shared),
            "model_independence": "correlated: same MediaPipe heavy model and similar pipeline",
            "use": "uncertainty floor only; does not move the fused central estimate",
            "fields": fields,
        })

    # Apply the largest repeat-run floor locally only where a fused measurement is supported.
    for point in out.get("fused_timeline", []):
        for field, floor in floors.items():
            u = point.get("fused_uncertainty", {}).get(field)
            if u is None or u.get("value") is None:
                continue
            u["repeat_run_floor"] = _r(floor, 3)
            u["value"] = _r(max(float(u["value"]), floor), 3)
    diagnostics = out.setdefault("fusion_diagnostics", {})
    diagnostics["repeat_run_validation"] = records
    diagnostics["repeatability_floors"] = {k: _r(v, 3) for k, v in floors.items()}
    return out


DEFINITIONS = {
    "time": "video time in seconds (broadcast replays are often slow motion)",
    "source_pass": "primary live broadcast pass or slow-motion replay",
    "phase": "manually checked coarse phase: inrun, takeoff, flight, landing or outrun",
    "normalized_jump_phase": "0 at the visually checked takeoff anchor and 1 at first "
                             "landing contact; used to align the replay with the primary pass",
    "canonical_primary_time": "replay time mapped to the primary-pass clock by linear "
                              "interpolation between takeoff and landing anchors",
    "subject_box": "tracked athlete bounding box in pixels and normalized image coordinates; "
                   "may exist even when the athlete is too small for a defensible pose",
    "subject_detected / pose_ok / ski_ok": "separate availability flags for athlete location, "
                                          "body pose, and ski geometry",
    "angle": "2-D angle (deg) between the body line (mid-ankle -> mid-shoulder) and the ski "
             "axis. Positive = body above the skis. null for frontal/rear views, outliers or "
             "when no ski was found.",
    "angle_leg / angle_torso": "same with mid-ankle -> mid-hip / mid-hip -> mid-shoulder",
    "angle_raw": "angle before outlier rejection (reported even for frontal views)",
    "outlier": "angle_raw > 15 deg from the median of its neighbours (+-0.3 s, same shot) or "
               "with < 2 such neighbours",
    "angle_smooth": "median of 3 neighbouring samples in the same shot",
    "body_inclination / ski_inclination": "vs image horizontal, deg (camera dependent)",
    "knee_angle / hip_angle": "mean of left/right interior 2-D joint angles, 180 = straight",
    "view": "side | oblique | frontal (estimated from body width ratio and ski V)",
    "confidence": "0..1 heuristic (pose visibility x ski support x view)",
    "proportion_consistency": "0..1 check that estimated fixed limb/torso length ratios agree "
                              "with this athlete's robust multi-frame proportions; used only "
                              "as a fusion weight, never to move landmarks",
    "camera_motion_px": "[dx, dy, response] global image shift since previous sample",
    "body.keypoints_2d": "33 MediaPipe landmarks: [x_px, y_px, z_rel_px, visibility]; z is "
                         "relative depth (smaller = closer to camera), same scale as x",
    "body.keypoints_3d": "MediaPipe world landmarks, metres, origin = mid-hip, axes aligned "
                         "with the camera (x right, y down, z away); model estimate",
    "body.joint_angles_2d / _3d": "interior angles, deg, 180 = straight. shoulder = upper "
                                  "arm vs trunk side (arm-trunk angle); ankle = shank vs foot; "
                                  "neck = head centre - mid-shoulder - mid-hip. 2-D values are "
                                  "null when a keypoint is not visible",
    "body.posture_3d": "view-independent posture from 3-D landmarks: leg_spread (angle "
                       "between thighs), arm_spread, trunk_twist, head_to_trunk, separations "
                       "in metres (approximate scale), centre of mass (m)",
    "body.segment_inclination_2d": "each segment vs image horizontal, deg, y up",
    "body.relative_to_ski_2d": "each segment vs the ski axis, deg (signed, + = above skis)",
    "body.distances_rel_2d": "image distances divided by body length (ankle->shoulder)",
    "body.center_of_mass_vs_ski": "body CoM (de Leva segment masses, without skis) relative "
                                  "to mid-ankle, along the ski (+ = towards tips) and above "
                                  "it, in body lengths",
    "skis": "per ski tail/tip points (px), length, inclination; v_angle_2d = opening between "
            "the skis in the image (meaningful in frontal/rear views)",
    "segments": "continuous airborne periods with statistics, take-off/landing estimates and "
                "overlay context (speed, athletes, texts)",
    "shots": "camera shots between detected cuts with a coarse type",
    "broadcast_info": "facts parsed from on-screen graphics (OCR)",
    "ocr_events": "all on-screen texts with first/last time and normalised box",
    "pass_quality": "location, pose and ski coverage for each guided pass and phase",
    "fused_timeline": "nonlinearly phase-aligned primary/replay observations plus robust smooth "
                      "multi-pass estimates and local disagreement uncertainty; does not imply "
                      "metric 3-D position",
    "fusion_diagnostics": "alignment control points, body-proportion consistency model, field "
                          "support, robust residuals and optional repeat-run validation used to "
                          "audit fused measurements",
}


def save_plot(out_json, png):
    """Create either a generic time plot or a profile-aware primary/replay comparison."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    d = out_json["data"]
    if out_json.get("analysis_profile"):
        # Known videos use normalized jump phase, allowing the live and replay shots to be
        # compared even though they occur at different video timestamps.
        fig, (ax, ax2) = plt.subplots(2, 1, figsize=(11, 7), sharex=True,
                                      gridspec_kw={"height_ratios": [1, 1.15]})
        colours = {"primary": "#1769aa", "replay": "#d45d00"}
        for name in ("primary", "replay"):
            pts = [p for p in d if p.get("source_pass") == name and
                   p.get("normalized_jump_phase") is not None and
                   0 <= p["normalized_jump_phase"] <= 1]
            angle = [p["angle"] if p.get("angle") is not None else np.nan for p in pts]
            ax.plot([p["normalized_jump_phase"] for p in pts], angle,
                    ".-", ms=4, lw=1, color=colours[name], label=f"{name}: side/oblique")
        ax.set_ylabel("body-to-ski angle [deg]")
        ax.set_title("Domen Prevc, Planica 254.5 m: phase-aligned posture measurements")
        fused = out_json.get("fused_timeline") or []
        fx = [p["normalized_jump_phase"] for p in fused]
        fa = [p.get("fused_measurements", {}).get("body_to_ski_angle_2d") for p in fused]
        fu = [p.get("fused_uncertainty", {}).get("body_to_ski_angle_2d", {}).get("value")
              for p in fused]
        if any(v is not None for v in fa):
            fav = np.array([v if v is not None else np.nan for v in fa], float)
            fuv = np.array([v if v is not None else np.nan for v in fu], float)
            ax.plot(fx, fav, color="#111", lw=2.2, label="robust fused estimate")
            ax.fill_between(fx, fav - fuv, fav + fuv, color="#111", alpha=.12,
                            label="local disagreement")
        ax.legend(loc="upper right", fontsize=8)

        replay = [p for p in d if p.get("source_pass") == "replay" and
                  p.get("normalized_jump_phase") is not None and
                  0 <= p["normalized_jump_phase"] <= 1 and p.get("pose_ok")]

        def smooth(field, radius=3):
            # A small running median removes isolated landmark jumps but retains real trends.
            vals = [p.get(field) for p in replay]
            out = []
            for i, value in enumerate(vals):
                win = [x for x in vals[max(0, i - radius):i + radius + 1] if x is not None]
                out.append(float(np.median(win)) if win and value is not None else np.nan)
            return out

        x = [p["normalized_jump_phase"] for p in replay]
        for field, label, colour in (("knee_angle", "knee", "#2e7d32"),
                                     ("hip_angle", "hip", "#7b1fa2"),
                                     ("shoulder_angle", "shoulder / arm-trunk", "#c62828")):
            ax2.plot(x, smooth(field), lw=.8, alpha=.3, color=colour,
                     label=f"{label}: replay raw")
            fused_field = field.replace("_angle", "_angle_2d")
            fy = [p.get("fused_measurements", {}).get(fused_field) for p in fused]
            if any(v is not None for v in fy):
                ax2.plot(fx, [v if v is not None else np.nan for v in fy], lw=1.8,
                         color=colour, label=f"{label}: fused")
        ax2.set_ylabel("joint angle [deg]")
        ax2.set_xlabel("normalised jump phase (0 = takeoff, 1 = first landing contact)")
        ax2.legend(loc="best", fontsize=7, ncol=2)
        for a in (ax, ax2):
            a.axvspan(0, 1, color="#eaf1f8", zorder=-2)
            a.axvline(0, color="#777", lw=.8)
            a.axvline(1, color="#777", lw=.8)
            a.grid(alpha=.25)
            a.set_xlim(-.03, 1.03)
        fig.tight_layout()
        fig.savefig(png, dpi=140)
        plt.close(fig)
        return
    # Without a profile, retain ordinary video time and shade every detected flight segment.
    fig, ax = plt.subplots(figsize=(11, 4))
    for seg in out_json["segments"]:
        ax.axvspan(seg["start"], seg["end"], color="#dde8f6", lw=0)
    first = True
    for seg in out_json["segments"]:
        pts = [p for p in d if p["segment"] == seg["id"]]
        t = [p["time"] for p in pts if p["angle"] is not None]
        a = [p["angle"] for p in pts if p["angle"] is not None]
        ax.plot(t, a, ".", color="#2a6fdb", ms=5, label="angle" if first else None)
        ts = [p["time"] if p.get("angle_smooth") is not None else np.nan for p in pts]
        as_ = [p["angle_smooth"] if p.get("angle_smooth") is not None else np.nan for p in pts]
        # NaNs deliberately break the line wherever no trustworthy angle was measured.
        ax.plot(ts, as_, "-", color="#1b3f7a", lw=1.2, alpha=.8,
                label="median of 3" if first else None)
        fr = [p["time"] for p in pts if p["view"] == "frontal"]
        if fr:
            ax.plot(fr, [0.03] * len(fr), "|", color="#c77", ms=6,
                    transform=ax.get_xaxis_transform(),
                    label="frontal view (no angle)" if first else None)
        first = False
    # zoom on the airborne part of the video
    if out_json["segments"]:
        t0 = out_json["segments"][0]["start"]
        t1 = out_json["segments"][-1]["end"]
        if t1 - t0 < 0.6 * out_json["video"]["duration_s"]:
            pad = max(1.0, 0.05 * (t1 - t0))
            ax.set_xlim(t0 - pad, t1 + pad)
    ax.set_xlabel("video time [s]")
    ax.set_ylabel("body-to-ski angle [deg]")
    ax.set_title("Ski jumper: body line vs skis (shaded = airborne segments)")
    ax.grid(alpha=.3)
    ax.legend(loc="upper right", fontsize=8)
    fig.tight_layout()
    fig.savefig(png, dpi=120)


def dump_json(obj, fp):
    """Write readable indented JSON while keeping short numeric coordinate lists on one line."""
    txt = json.dumps(obj, indent=1, ensure_ascii=False)
    txt = re.sub(r"\[\s*([-0-9.eE,\s]*?|null|true|false)\s*\]",
                 lambda m: "[" + re.sub(r"\s+", " ", m.group(1)).replace(" ,", ",") + "]"
                 if "\n" in m.group(0) else m.group(0), txt)
    txt = re.sub(r"\[((?:\s*(?:-?[0-9.eE]+|null),?)+)\s*\]",
                 lambda m: "[" + ", ".join(x.strip() for x in m.group(1).split(",")) + "]", txt)
    fp.write(txt)


CSV_GROUPS = ("joint_angles_2d", "joint_angles_3d", "posture_3d", "relative_to_ski_2d",
              "segment_inclination_2d", "distances_rel_2d", "center_of_mass_vs_ski")


def write_csv(out, path):
    """Flatten top-level and selected nested scalar measurements into one row per sample."""
    import csv
    rows = []
    for d in out["data"]:
        # Dictionaries/lists do not fit a flat CSV cell layout, so start with scalar fields.
        r = {k: v for k, v in d.items() if not isinstance(v, (dict, list))}
        body = d.get("body") or {}
        # Prefix nested measurement names (for example joint_angles_3d.left_knee) so column
        # meaning remains clear and duplicate names from different groups cannot collide.
        for g in CSV_GROUPS:
            for k, v in (body.get(g) or {}).items():
                if not isinstance(v, list):
                    r[f"{g}.{k}"] = v
        sk = d.get("skis") or {}
        for k in ("v_angle_2d", "axis_inclination_2d", "visible_length_rel"):
            r[f"skis.{k}"] = sk.get(k)
        rows.append(r)
    cols = []
    for r in rows:
        cols += [c for c in r if c not in cols]
    with open(path, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=cols)
        w.writeheader()
        w.writerows(rows)


def write_fusion_csv(out, path):
    """Write one auditable fused row per primary-pass phase, including uncertainty/support."""
    import csv
    rows = []
    for point in out.get("fused_timeline", []):
        row = {k: point.get(k) for k in ("canonical_primary_time", "normalized_jump_phase",
                                         "phase", "primary_time", "replay_time",
                                         "aligned_replay_phase", "alignment_phase_error",
                                         "posture_source", "posture_pose_quality",
                                         "posture_proportion_consistency")}
        for name, value in point.get("fused_measurements", {}).items():
            row[name] = value
            u = point.get("fused_uncertainty", {}).get(name) or {}
            row[f"{name}.uncertainty"] = u.get("value")
            row[f"{name}.repeat_run_floor"] = u.get("repeat_run_floor")
            row[f"{name}.n_observations"] = u.get("n")
            row[f"{name}.sources"] = "+".join(u.get("sources") or [])
        rows.append(row)
    if not rows:
        return
    cols = []
    for row in rows:
        cols += [k for k in row if k not in cols]
    with open(path, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=cols)
        writer.writeheader()
        writer.writerows(rows)


def main():
    """Parse command-line options and run the high-level analyse -> serialize workflow."""
    # 1) Define the command-line interface.  argparse also generates `--help` automatically.
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("source", help="video file or URL (YouTube etc.)")
    ap.add_argument("-o", "--output", default=None, help="output JSON (default <video>.angles.json)")
    ap.add_argument("--step", type=float, default=0.1, help="sampling step in seconds (0.1)")
    ap.add_argument("--start", type=float, default=0.0, help="analyse from this time [s]")
    ap.add_argument("--end", type=float, default=None, help="analyse until this time [s]")
    ap.add_argument("--all-frames", action="store_true",
                    help="write every sampled point, not only airborne ones")
    ap.add_argument("--no-keypoints", action="store_true",
                    help="omit raw 2-D/3-D keypoints (smaller JSON; measures are kept)")
    ap.add_argument("--ocr-step", type=float, default=0.5,
                    help="read on-screen graphics every N seconds (0 = off)")
    ap.add_argument("--fast", action="store_true", help="use the lighter pose model")
    ap.add_argument("--models", default=str(Path(__file__).with_name("models")))
    ap.add_argument("--cache", default=str(Path(__file__).with_name("video_cache")))
    ap.add_argument("--max-height", type=int, default=720)
    ap.add_argument("--debug-video", default=None, help="write annotated mp4 (1 frame per step)")
    ap.add_argument("--plot", default=None, help="write PNG plot of angle over time")
    ap.add_argument("--csv", default=None, help="also write a flat CSV of all scalar measures")
    ap.add_argument("--fusion-csv", default=None,
                    help="write phase-aligned robust multi-pass estimates and uncertainty")
    ap.add_argument("--comparison-run", action="append", default=[],
                    help="earlier result JSON used as a correlated repeatability check; repeatable")
    ap.add_argument("--source-url", default=None,
                    help="for a local file: URL it came from (to add title/uploader/... metadata)")
    ap.add_argument("--profile", choices=sorted(ANALYSIS_PROFILES), default=None,
                    help="guided broadcast profile (limits analysis to verified subject windows, "
                         "rejects overlays, and aligns replay timing)")
    a = ap.parse_args()

    # 2) Resolve a local path.  URL sources are downloaded; local files pass through unchanged.
    path, info = resolve_video(a.source, Path(a.cache), a.max_height)
    if info is None and a.source_url:
        info = fetch_info(a.source_url)
    print(f"[video] {path}", file=sys.stderr)

    # 3) Run computer vision first, then separately build the serializable output structure.
    S, segs, meta = analyse_video(path, a.step, a.start, a.end, Path(a.models),
                                  heavy=not a.fast, debug_video=a.debug_video,
                                  ocr_step=a.ocr_step, profile_name=a.profile)
    out = build_json(a.source, path, S, segs, meta, a.step,
                     a.all_frames or bool(a.profile),
                     keypoints=not a.no_keypoints, video_info=info)
    if a.comparison_run:
        add_run_comparisons(out, a.comparison_run)

    # 4) JSON is the primary output.  CSV and the plot are optional views of the same result.
    op = a.output or str(Path(path).with_suffix(".angles.json"))
    with open(op, "w", encoding="utf-8") as f:
        dump_json(out, f)
    print(f"[done] {len(out['data'])} points, {len(segs)} airborne segments -> {op}",
          file=sys.stderr)
    for sg in out["segments"]:
        st = sg["stats"]["angle_body_ski"] or {}
        print(f"  segment {sg['id']}: {sg['start']:.1f}-{sg['end']:.1f}s  "
              f"angle measured {sg['n_angle_measured']}/{sg['n_points']}  "
              f"mean {st.get('mean')}  speed {sg['overlay']['speed_kmh']}",
              file=sys.stderr)
    bi = out["broadcast_info"]
    if bi["athletes"]:
        print("  athletes on screen: " + ", ".join(f"{x['name']} ({x['nation']})"
                                                   for x in bi["athletes"]), file=sys.stderr)
    if a.csv:
        write_csv(out, a.csv)
    if a.fusion_csv:
        write_fusion_csv(out, a.fusion_csv)
    if a.plot:
        save_plot(out, a.plot)


if __name__ == "__main__":
    main()
