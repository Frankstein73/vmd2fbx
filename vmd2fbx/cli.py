"""Command-line interface for vmd2fbx."""
from __future__ import annotations

import argparse
import sys
from pathlib import Path
from typing import List, Optional

from . import __version__, convert_vmd_to_fbx
from .standard_mmd import DEFAULT_ARM_ANGLE_DEG


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(
        prog="vmd2fbx",
        description=(
            "Bake an MMD (.vmd) motion into a Mixamo standard humanoid FK skeleton (.fbx) "
            "using MMD 9.32-faithful Bezier interpolation, CCD IK, and append evaluation."
        ),
    )
    p.add_argument("input_vmd", type=Path, help="Input .vmd motion file")
    p.add_argument(
        "output_fbx",
        type=Path,
        nargs="?",
        default=None,
        help="Output .fbx path (default: same path with .fbx extension)",
    )
    p.add_argument("--start", type=int, default=0, help="Start frame (default: 0)")
    p.add_argument("--end", type=int, default=None, help="End frame (default: last VMD keyframe)")
    p.add_argument("--fps", type=float, default=30.0, help="Output FBX frame rate (default: 30.0)")
    p.add_argument(
        "--arm-angle",
        type=float,
        default=DEFAULT_ARM_ANGLE_DEG,
        help=f"MMD reference A-pose arm drop angle in degrees (default: {DEFAULT_ARM_ANGLE_DEG}; use 0 for T-pose VMDs)",
    )
    p.add_argument(
        "--auto-ground",
        action="store_true",
        help="Shift Hips Y by a single global constant so the 2nd-percentile foot sole height sits on Y=0",
    )
    p.add_argument("--take", type=str, default=None, help="FBX animation stack / take name (default: input filename stem)")
    p.add_argument("-q", "--quiet", action="store_true", help="Suppress summary output")
    p.add_argument("-V", "--version", action="version", version=f"%(prog)s {__version__}")
    return p


def main(argv: Optional[List[str]] = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)

    in_path: Path = args.input_vmd
    if not in_path.is_file():
        print(f"error: input file not found: {in_path}", file=sys.stderr)
        return 2

    out_path: Path = args.output_fbx if args.output_fbx is not None else in_path.with_suffix(".fbx")

    try:
        anim = convert_vmd_to_fbx(
            in_path,
            out_path,
            start_frame=args.start,
            end_frame=args.end,
            fps=args.fps,
            arm_angle_deg=args.arm_angle,
            auto_ground=args.auto_ground,
            take_name=args.take,
        )
    except Exception as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 1

    if not args.quiet:
        frames = anim.end_frame - anim.start_frame + 1
        ground_note = f", auto-ground {anim.ground_offset_cm:+.2f} cm" if args.auto_ground else ""
        print(
            f"Baked {in_path.name} -> {out_path} "
            f"({frames} frames [{anim.start_frame}..{anim.end_frame}] @ {anim.fps:g} fps, "
            f"{anim.matched_tracks} MMD tracks matched{ground_note})"
        )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
