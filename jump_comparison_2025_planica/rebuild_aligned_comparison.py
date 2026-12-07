"""Rebuild the frame-aligned Planica 2025 comparison artifacts.

Requirements: Python 3, Pillow, and ffmpeg.  The script reads
alignment_manifest.csv, so every timing choice remains visible and editable.
All source clips are 25 fps; corrected references therefore use 0.04 s steps.
"""

from __future__ import annotations

import csv
import os
import shutil
import subprocess
import tempfile
from dataclasses import dataclass
from pathlib import Path

from PIL import Image, ImageDraw, ImageFont


ROOT = Path(__file__).resolve().parent
MANIFEST = ROOT / "alignment_manifest.csv"
VIDEO_OUTPUT = ROOT / "takeoff_aligned_comparison.mp4"
PHASE_OUTPUT = ROOT / "phase_comparison.jpg"
REFERENCE_OUTPUT = ROOT / "takeoff_reference_frames.jpg"
EARLY_OUTPUT = ROOT / "early_flight_comparison.jpg"

FPS = 25
FRAME_S = 1 / FPS
PRE_ROLL_S = 0.60
VIDEO_DURATION_S = 8.20
PANEL_W, PANEL_H = 640, 360
CELL_W, CELL_H = 480, 270
PHASE_OFFSETS_S = (0.32, 1.00, 2.00, 3.00, 4.00, 5.00, 6.00)
EARLY_OFFSETS_S = (0.72, 0.80, 0.88, 0.96, 1.04)


@dataclass(frozen=True)
class Jump:
    filename: str
    label: str
    old_reference_s: float
    corrected_reference_s: float
    correction_s: float
    uncertainty_s: float
    reference_definition: str


def load_manifest() -> list[Jump]:
    with MANIFEST.open(newline="", encoding="utf-8") as handle:
        rows = list(csv.DictReader(handle))
    return [
        Jump(
            filename=row["filename"],
            label=row["label"],
            old_reference_s=float(row["old_reference_s"]),
            corrected_reference_s=float(row["corrected_reference_s"]),
            correction_s=float(row["correction_s"]),
            uncertainty_s=float(row["uncertainty_s"]),
            reference_definition=row["reference_definition"],
        )
        for row in rows
    ]


def find_ffmpeg() -> str:
    env_exe = os.environ.get("FFMPEG_EXE")
    if env_exe and Path(env_exe).is_file():
        return env_exe
    path_exe = shutil.which("ffmpeg")
    if path_exe:
        return path_exe
    bundled = ROOT.parent / ".video_tools" / "imageio_ffmpeg" / "binaries"
    matches = sorted(bundled.glob("ffmpeg-*.exe"))
    if matches:
        return str(matches[-1])
    raise RuntimeError("ffmpeg not found; set FFMPEG_EXE or install ffmpeg")


def run(command: list[str]) -> None:
    print(" ".join(command))
    subprocess.run(command, check=True)


def escape_drawtext(value: str) -> str:
    return value.replace("\\", "\\\\").replace(":", r"\:").replace("'", r"\'")


def drawtext_filter(label: str) -> str:
    font = Path(os.environ.get("WINDIR", r"C:\Windows")) / "Fonts" / "arial.ttf"
    font_part = ""
    if font.is_file():
        font_value = str(font).replace("\\", "/").replace(":", r"\:")
        font_part = f"fontfile='{font_value}':"
    return (
        f"drawtext={font_part}text='{escape_drawtext(label)}':"
        "x=10:y=10:fontsize=24:fontcolor=white:borderw=2:bordercolor=black@0.85"
    )


def build_video(ffmpeg: str, jumps: list[Jump]) -> None:
    command = [ffmpeg, "-y", "-hide_banner", "-loglevel", "warning"]
    for jump in jumps:
        command.extend(["-i", str(ROOT / jump.filename)])

    chains: list[str] = []
    for index, jump in enumerate(jumps):
        start = jump.corrected_reference_s - PRE_ROLL_S
        chains.append(
            f"[{index}:v]trim=start={start:.2f}:duration={VIDEO_DURATION_S:.2f},"
            f"setpts=PTS-STARTPTS,fps={FPS},scale={PANEL_W}:{PANEL_H},"
            f"{drawtext_filter(jump.label)}[v{index}]"
        )
    layout = "0_0|640_0|1280_0|320_360|960_360"
    chains.append(
        "[v0][v1][v2][v3][v4]"
        f"xstack=inputs=5:layout={layout}:fill=black[out]"
    )
    command.extend(
        [
            "-filter_complex",
            ";".join(chains),
            "-map",
            "[out]",
            "-an",
            "-r",
            str(FPS),
            "-c:v",
            "libx264",
            "-preset",
            "medium",
            "-crf",
            "18",
            "-pix_fmt",
            "yuv420p",
            "-movflags",
            "+faststart",
            str(VIDEO_OUTPUT),
        ]
    )
    run(command)


def extract_frame(ffmpeg: str, source: Path, time_s: float, output: Path, size: tuple[int, int]) -> None:
    width, height = size
    run(
        [
            ffmpeg,
            "-y",
            "-hide_banner",
            "-loglevel",
            "error",
            "-ss",
            f"{time_s:.2f}",
            "-i",
            str(source),
            "-frames:v",
            "1",
            "-vf",
            f"scale={width}:{height}:force_original_aspect_ratio=decrease,"
            f"pad={width}:{height}:(ow-iw)/2:(oh-ih)/2:black",
            str(output),
        ]
    )


def font(size: int, bold: bool = False) -> ImageFont.ImageFont:
    windows = Path(os.environ.get("WINDIR", r"C:\Windows")) / "Fonts"
    candidates = [windows / ("arialbd.ttf" if bold else "arial.ttf")]
    for candidate in candidates:
        if candidate.is_file():
            return ImageFont.truetype(str(candidate), size=size)
    return ImageFont.load_default()


def caption(draw: ImageDraw.ImageDraw, text: str, xy: tuple[int, int], size: int = 22) -> None:
    selected_font = font(size, bold=True)
    x, y = xy
    box = draw.textbbox((x, y), text, font=selected_font, stroke_width=2)
    draw.rectangle((box[0] - 5, box[1] - 3, box[2] + 5, box[3] + 3), fill=(0, 0, 0, 175))
    draw.text((x, y), text, font=selected_font, fill="white", stroke_width=2, stroke_fill="black")


def build_phase_sheet(ffmpeg: str, jumps: list[Jump], work: Path) -> None:
    sheet = Image.new("RGB", (CELL_W * len(PHASE_OFFSETS_S), CELL_H * len(jumps)), "black")
    for row, jump in enumerate(jumps):
        for column, offset in enumerate(PHASE_OFFSETS_S):
            frame_path = work / f"phase_{row}_{column}.png"
            extract_frame(
                ffmpeg,
                ROOT / jump.filename,
                jump.corrected_reference_s + offset,
                frame_path,
                (CELL_W, CELL_H),
            )
            frame = Image.open(frame_path).convert("RGB")
            draw = ImageDraw.Draw(frame, "RGBA")
            if column == 0:
                caption(draw, jump.label, (10, 8), 20)
            offset_text = f"+{offset:.2f} s" if offset < 1 else f"+{offset:.0f} s"
            time_box = draw.textbbox((0, 0), offset_text, font=font(20, bold=True), stroke_width=2)
            text_width = time_box[2] - time_box[0]
            caption(draw, offset_text, (CELL_W - text_width - 12, 8), 20)
            sheet.paste(frame, (column * CELL_W, row * CELL_H))
    grid = ImageDraw.Draw(sheet)
    for x in range(CELL_W, sheet.width, CELL_W):
        grid.line((x, 0, x, sheet.height), fill="white", width=2)
    for y in range(CELL_H, sheet.height, CELL_H):
        grid.line((0, y, sheet.width, y), fill="white", width=2)
    sheet.save(PHASE_OUTPUT, quality=95, subsampling=0)


def build_early_sheet(ffmpeg: str, jumps: list[Jump], work: Path) -> None:
    sheet = Image.new("RGB", (CELL_W * len(EARLY_OFFSETS_S), CELL_H * len(jumps)), "black")
    for row, jump in enumerate(jumps):
        for column, offset in enumerate(EARLY_OFFSETS_S):
            frame_path = work / f"early_{row}_{column}.png"
            extract_frame(
                ffmpeg,
                ROOT / jump.filename,
                jump.corrected_reference_s + offset,
                frame_path,
                (CELL_W, CELL_H),
            )
            frame = Image.open(frame_path).convert("RGB")
            draw = ImageDraw.Draw(frame, "RGBA")
            if column == 0:
                caption(draw, jump.label, (10, 8), 20)
            offset_text = f"+{offset:.2f} s"
            time_box = draw.textbbox((0, 0), offset_text, font=font(20, bold=True), stroke_width=2)
            text_width = time_box[2] - time_box[0]
            caption(draw, offset_text, (CELL_W - text_width - 12, 8), 20)
            sheet.paste(frame, (column * CELL_W, row * CELL_H))
    grid = ImageDraw.Draw(sheet)
    for x in range(CELL_W, sheet.width, CELL_W):
        grid.line((x, 0, x, sheet.height), fill="white", width=2)
    for y in range(CELL_H, sheet.height, CELL_H):
        grid.line((0, y, sheet.width, y), fill="white", width=2)
    sheet.save(EARLY_OUTPUT, quality=95, subsampling=0)


def build_reference_sheet(ffmpeg: str, jumps: list[Jump], work: Path) -> None:
    canvas = Image.new("RGB", (PANEL_W * 3, PANEL_H * 2), "black")
    positions = ((0, 0), (PANEL_W, 0), (PANEL_W * 2, 0), (PANEL_W // 2, PANEL_H), (PANEL_W * 3 // 2, PANEL_H))
    for index, (jump, position) in enumerate(zip(jumps, positions, strict=True)):
        frame_path = work / f"reference_{index}.png"
        extract_frame(
            ffmpeg,
            ROOT / jump.filename,
            jump.corrected_reference_s,
            frame_path,
            (PANEL_W, PANEL_H),
        )
        frame = Image.open(frame_path).convert("RGB")
        draw = ImageDraw.Draw(frame, "RGBA")
        caption(draw, f"{jump.label} | t={jump.corrected_reference_s:.2f}s", (10, 8), 22)
        canvas.paste(frame, position)
    canvas.save(REFERENCE_OUTPUT, quality=95, subsampling=0)


def main() -> None:
    ffmpeg = find_ffmpeg()
    jumps = load_manifest()
    if len(jumps) != 5:
        raise RuntimeError(f"expected five jumps, found {len(jumps)}")
    build_video(ffmpeg, jumps)
    with tempfile.TemporaryDirectory(prefix="planica_alignment_") as workdir:
        work = Path(workdir)
        build_phase_sheet(ffmpeg, jumps, work)
        build_early_sheet(ffmpeg, jumps, work)
        build_reference_sheet(ffmpeg, jumps, work)
    print(f"wrote {VIDEO_OUTPUT}")
    print(f"wrote {PHASE_OUTPUT}")
    print(f"wrote {EARLY_OUTPUT}")
    print(f"wrote {REFERENCE_OUTPUT}")


if __name__ == "__main__":
    main()
