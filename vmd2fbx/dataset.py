"""Compose NatsumiSan actors on the original 30 Hz timeline."""

import argparse
import json
import re
import subprocess
import zipfile
from pathlib import Path

from . import bake_vmd_to_mixamo, write_fbx
from .vmd import load_vmd_bytes


def windows(keys, end):
    """Inclusive visible intervals. A model starts visible unless keyed otherwise."""
    start = 0
    for frame, visible in sorted(keys.items()):
        if frame > end:
            break
        if visible and start is None:
            start = frame
        elif not visible and start is not None:
            if frame > start:
                yield start, frame - 1
            start = None
    if start is not None:
        yield start, end


def schedule(spans, end, cuts=None, lead=0):
    """Resolve overlaps without stretching time or silently filling holes."""
    if not spans or spans[0][0] != lead or spans[-1][1] != end:
        raise ValueError("Incomplete actor coverage")
    if cuts is not None and len(cuts) != len(spans) - 1:
        raise ValueError("Wrong cut count")
    starts = [lead]
    review = []
    for i, ((a, b), (c, d)) in enumerate(zip(spans, spans[1:])):
        if not a < c <= b + 1 or d <= b:
            raise ValueError(f"Gap or unordered parts: {spans}")
        cut = (c + b + 1) // 2 if cuts is None else cuts[i]
        if type(cut) is not int or not max(starts[-1] + 1, c) <= cut <= b + 1:
            raise ValueError(f"Invalid cut {cut}")
        starts.append(cut)
        if c <= b:
            review.append(
                dict(
                    overlap=[c, b],
                    first_new_frame=cut,
                    method="midpoint" if cuts is None else "manual",
                )
            )
    return list(zip(starts, [t - 1 for t in starts[1:]] + [end])), review


def compose(parts, ranges):
    result = None
    for motion, (start, stop) in zip(parts, ranges):
        clip = bake_vmd_to_mixamo(motion, start_frame=start, end_frame=stop)
        if not clip.matched_tracks:
            raise ValueError("No MMD tracks matched")
        if result is None:
            result = clip
            continue
        if (
            result.end_frame + 1 != start
            or result.bone_rotations_deg.keys() != clip.bone_rotations_deg.keys()
        ):
            raise ValueError("Incompatible clips")
        result.hips_translations.extend(clip.hips_translations)
        for name, values in clip.bone_rotations_deg.items():
            result.bone_rotations_deg[name].extend(values)
        result.end_frame = stop
    return result


def process(group, spec, rows, archive, names, out, plan, layers=False):
    end = round(rows[0]["seconds"] * 30) - 1
    if any(
        round(r["seconds"] * 30) - 1 != end or r["dancers"] != len(spec["actors"]) for r in rows
    ):
        raise ValueError(f"Inconsistent manifest: {group}")
    if spec["source"] not in [r["source"] for r in rows]:
        raise ValueError(f"Unexpected source: {group}")
    report = dict(group=group, tasks=[r["id"] for r in rows], fps=30, end=end, actors=[])
    for index, actor in enumerate(spec["actors"]):
        paths = [f"body/{i:03d}.vmd" for i in actor]
        parts = [load_vmd_bytes(archive.read(p)) for p in paths]
        spans = [list(windows(m.visibility, end)) for m in parts]
        if any(len(s) != 1 for s in spans):
            raise ValueError(f"Expected one visible interval per file: {spans}")
        spans = [s[0] for s in spans]
        lead = spec.get("hidden_lead_in", 0)
        cuts = spec.get("cuts", {}).get(str(index))
        ranges, review = schedule(spans, end, cuts, lead)
        files = []
        for path, motion, visible, used in zip(paths, parts, spans, ranges):
            if not motion.bone_tracks or motion.max_frame < used[0]:
                raise ValueError(f"No usable motion: {path}")
            files.append(
                dict(
                    path=path,
                    origin=names[path][1],
                    visible=visible,
                    used=used,
                    last_key=motion.max_frame,
                    held_tail=max(0, used[1] - motion.max_frame),
                )
            )
        fbx = f"actor-{index}.fbx"
        info = dict(files=files, transitions=review, fbx=fbx)
        report["actors"].append(info)
        if not plan:
            if layers and len(parts) > 1:
                for j, (motion, span, file) in enumerate(zip(parts, spans, files)):
                    file["layer"] = f"actor-{index}-part-{j}.fbx"
                    clip = bake_vmd_to_mixamo(motion, start_frame=span[0], end_frame=span[1])
                    write_fbx(out / file["layer"], clip, take_name=f"{group}-{index}-{j}")
            anim = compose(parts, ranges)
            if len(anim.hips_translations) != end - lead + 1:
                raise ValueError("Frame count mismatch")
            info["hips_cm"] = {
                t: anim.hips_translations[t - lead]
                for t in sorted(
                    {v for pair in ranges for v in pair} | set(range(lead, end + 1, 120))
                )
            }
            write_fbx(out / fbx, anim, take_name=f"{group}-{index}")
    return report


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("root", type=Path)
    p.add_argument("output", type=Path)
    p.add_argument("--config", type=Path, default=Path("dataset/natsumi.json"))
    p.add_argument("--groups", nargs="+")
    p.add_argument("--plan", action="store_true")
    p.add_argument("--layers", action="store_true", help="Also export overlapping source models")
    p.add_argument(
        "--blender", help="Blender 4.5 executable for reference export (trusted datasets only)"
    )
    args = p.parse_args()
    config = json.loads(args.config.read_bytes())
    manifest = [
        json.loads(l) for l in (args.root / "manifest.jsonl").read_bytes().splitlines() if l.strip()
    ]
    raw = args.root / "raw"
    names = json.loads((raw / "actions.json").read_bytes())
    groups = args.groups or sorted({r["group"] for r in manifest})
    if (
        args.output.resolve() in [args.root.resolve(), *args.root.resolve().parents]
        or args.root.resolve() in args.output.resolve().parents
    ):
        raise ValueError("Use a separate output directory")
    with zipfile.ZipFile(raw / "motions.zip") as archive:
        for group in groups:
            if not re.fullmatch(r"natsumi-[0-9]{3}", group):
                raise ValueError(group)
            rows = [r for r in manifest if r["group"] == group]
            if not rows:
                raise ValueError(group)
            out = args.output / group
            out.mkdir(parents=True, exist_ok=False)
            report = process(
                group, config[group], rows, archive, names, out, args.plan, args.layers
            )
            (out / ("plan.json" if args.plan else "timeline.json")).write_text(
                json.dumps(report, ensure_ascii=False, indent=2, allow_nan=False), encoding="utf8"
            )
            if args.blender and not args.plan:
                script = Path(__file__).resolve().parents[1] / "dataset" / "reference.py"
                command = [
                    args.blender,
                    "-b",
                    "--factory-startup",
                    "--disable-autoexec",
                    "--python-exit-code",
                    "1",
                    "-P",
                    str(script),
                    "--",
                    str(args.root.resolve()),
                    str(out.resolve()),
                ]
                subprocess.run(command, check=True)
                if args.layers:
                    subprocess.run(command + ["--layers"], check=True)
            print(group, report["end"] + 1, len(report["actors"]), flush=True)


if __name__ == "__main__":
    main()
