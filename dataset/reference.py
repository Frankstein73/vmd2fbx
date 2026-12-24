"""Run in Blender 4.5 with --python-exit-code 1 -P dataset/reference.py -- ROOT GROUP_DIR."""

import json
import math
import runpy
import sys
from pathlib import Path

import bpy
from mathutils import Vector


def mapping():
    names = dict(
        pelvis="Hips",
        spine_01="Spine",
        spine_02="Spine1",
        spine_03="Spine2",
        neck_01="Neck",
        Head="Head",
    )
    for suffix, side in [("l", "Left"), ("r", "Right")]:
        for src, dst in dict(
            clavicle="Shoulder",
            upperarm="Arm",
            lowerarm="ForeArm",
            hand="Hand",
            thigh="UpLeg",
            calf="Leg",
            foot="Foot",
            ball="ToeBase",
            ball_leaf="Toe_End",
        ).items():
            names[f"{src}_{suffix}"] = side + dst
        for digit in ("Thumb", "Index", "Middle", "Ring", "Pinky"):
            for i in range(1, 5):
                leaf = "_leaf" if i == 4 else ""
                names[f"{digit.lower()}_0{i}{leaf}_{suffix}"] = f"{side}Hand{digit}{i}"
    return {k: "mixamorig:" + v for k, v in names.items()}


def bind(template, rig):
    # Transfer only geometry and weights from the T-pose. No source actions.
    old = template.find_armature()
    names = mapping()
    rig["joint_map"] = json.dumps(names)
    obj = template.copy()
    obj.data = template.data.copy()
    obj.animation_data_clear()
    obj.parent = None
    obj.matrix_world.identity()
    obj.modifiers.clear()
    obj.constraints.clear()
    bpy.context.collection.objects.link(obj)
    obj.modifiers.new("Skin", "ARMATURE").object = rig
    scale = 0.83
    offsets = {}
    for g in obj.vertex_groups:
        if g.name in names:
            target = names[g.name]
            offsets[g.index] = (
                rig.matrix_world @ rig.data.bones[target].head_local
                - (old.matrix_world @ old.data.bones[g.name].head_local) * scale
            )
            g.name = target
    for v in obj.data.vertices:
        weights = [
            (offsets[g.group], g.weight) for g in v.groups if g.weight > 0 and g.group in offsets
        ]
        total = sum(w for _, w in weights)
        if total < 0.99:
            raise ValueError(f"Unmapped skin weights on vertex {v.index}: {total}")
        v.co = (template.matrix_world @ v.co) * scale + sum(
            (d * w for d, w in weights), Vector()
        ) / total
    obj.data.update()
    return obj


def visibility(body, start, end, last):
    for frame in sorted({0, start, end + 1}):
        if frame <= last:
            body.hide_viewport = body.hide_render = not start <= frame <= end
            for key in ("hide_render", "hide_viewport"):
                body.keyframe_insert(key, frame=frame)


def build(root, folder, layers=False):
    timeline = json.loads((folder / "timeline.json").read_bytes())
    bpy.ops.wm.read_factory_settings(use_empty=True)
    scene = bpy.context.scene
    scene.render.fps = 30
    scene.render.fps_base = 1
    scene.frame_start = 0
    scene.frame_end = timeline["end"]
    with bpy.data.libraries.load(str(root / "private/natsumi-001/reference.blend"), link=False) as (
        _,
        data,
    ):
        data.objects = ["Mannequin"]
    template = data.objects[0]
    actors = timeline["actors"]
    if layers:
        actors = [
            (
                dict(fbx=part["layer"], files=[dict(used=part["visible"])])
                if "layer" in part
                else actor
            )
            for actor in actors
            for part in actor["files"]
        ]
        if any(len(a["files"]) != 1 for a in actors):
            raise ValueError("Bake with --layers first")
    for i, actor in enumerate(actors):
        before = set(scene.objects)
        bpy.ops.import_scene.fbx(filepath=str(folder / actor["fbx"]), anim_offset=0.0)
        (rig,) = [o for o in scene.objects if o not in before and o.type == "ARMATURE"]
        rig.name = f"Dancer {i+1}"
        first = actor["files"][0]["used"][0]
        action = rig.animation_data.action
        last = actor["files"][-1]["used"][1]
        if tuple(round(t) for t in action.frame_range) != (first, last):
            raise ValueError(f"Bad FBX frame range {action.frame_range}")
        body = bind(template, rig)
        if first or last != timeline["end"]:
            visibility(body, first, last, timeline["end"])
        body.name = f"Body {i+1}"
        # Prevent subframe blending across hard cuts.
        for part in actor["files"][1:]:
            frame = part["used"][0] - 1
            for curve in action.fcurves:
                key = curve.keyframe_points[frame - first]
                if round(key.co.x) != frame:
                    raise ValueError("Unexpected FBX sampling")
                key.interpolation = "CONSTANT"
    bpy.data.objects.remove(template, do_unlink=True)
    bpy.data.orphans_purge(do_recursive=True)
    scene.frame_set(0)
    path = folder / ("layers.blend" if layers else "reference.blend")
    if path.exists():
        raise FileExistsError(path)
    bpy.ops.wm.save_as_mainfile(filepath=str(path), compress=True)
    bpy.ops.wm.open_mainfile(filepath=str(path), load_ui=False, use_scripts=False)
    scene = bpy.context.scene
    if layers:
        checks = 0
        for i, actor in enumerate(actors):
            lo, hi = actor["files"][0]["used"]
            body = scene.objects[f"Body {i+1}"]
            for t in sorted({0, lo - 1, lo, hi, hi + 1, timeline["end"]}):
                if 0 <= t <= timeline["end"]:
                    scene.frame_set(t)
                    if (
                        body.hide_render != (t < lo or t > hi)
                        or body.hide_viewport != body.hide_render
                    ):
                        raise ValueError(f"Wrong visibility: {i} at {t}")
                    checks += 1
        print("LAYER CHECKS", checks)
        return
    errors = []
    for i, actor in enumerate(timeline["actors"]):
        rig = scene.objects[f"Dancer {i+1}"]
        for frame, (x, y, z) in actor["hips_cm"].items():
            scene.frame_set(int(frame))
            pos = rig.matrix_world @ rig.pose.bones["mixamorig:Hips"].head
            errors.append(math.dist(pos, (x / 100, -z / 100, y / 100)) * 1000)
    if not max(errors) < 0.2:
        raise ValueError(f"Hips import error {max(errors)} mm")
    # Use the dataset's own extractor on the reopened scene.
    gold = folder / "gold.json"
    sys.argv = ["motion.py", str(gold)]
    runpy.run_path(str(root / "src/motion.py"), run_name="__main__")
    result = json.loads(gold.read_bytes())
    old = json.loads((root / "private" / timeline["group"] / "gold.json").read_bytes())
    if (
        len(result["tracks"]) != len(timeline["actors"])
        or abs(result["seconds"] - (timeline["end"] + 1) / 30) > 1e-5
    ):
        raise ValueError("Bad duration or actor count")

    def still(data):
        out = []
        for poses in data["tracks"]:
            if len(poses) != 121 or any(len(p) != 14 for p in poses):
                raise ValueError("Unexpected sample dimensions")
            out.append(
                [
                    k
                    for k, (a, b) in enumerate(zip(poses, poses[1:]))
                    if max(map(math.dist, a, b)) < 0.003
                ]
            )
        return out

    stats = dict(
        group=timeline["group"],
        frames=timeline["end"] + 1,
        actors=len(result["tracks"]),
        hips_checks=len(errors),
        max_hips_mm=max(errors),
        old_still=still(old),
        new_still=still(result),
    )
    if timeline["group"] == "natsumi-060" and set(range(50, 74)).intersection(
        stats["new_still"][0]
    ):
        raise ValueError("Drama freeze regression")
    (folder / "validation.json").write_text(json.dumps(stats, allow_nan=False, indent=2))
    print("VALIDATED", stats)


if __name__ == "__main__":
    args = sys.argv[sys.argv.index("--") + 1 :]
    build(Path(args[0]).resolve(), Path(args[1]).resolve(), layers="--layers" in args)
