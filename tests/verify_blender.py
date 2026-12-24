"""Headless Blender verification script for vmd2fbx exported FBX files.

Usage:
    blender --background --factory-startup --python tests/verify_blender.py -- <fbx_path> <expected_json>
"""
from __future__ import annotations

import json
import math
import sys

import bpy


def _fbx_cm_to_blender_m(p):
    """Blender's FBX importer maps FBX (RH, +X Left, +Y Up, +Z Front, cm) to
    Blender (RH, +X Left, -Y Front, +Z Up, meters): (x/100, -z/100, y/100)."""
    return (p[0] / 100.0, -p[2] / 100.0, p[1] / 100.0)


def main() -> int:
    argv = sys.argv[sys.argv.index("--") + 1 :]
    fbx_path, expected_path = argv[0], argv[1]
    expected = json.loads(open(expected_path, encoding="utf-8").read())

    # Clear default scene
    bpy.ops.wm.read_factory_settings(use_empty=True)
    res = bpy.ops.import_scene.fbx(filepath=fbx_path, anim_offset=0.0)
    assert "FINISHED" in res, f"FBX import failed: {res}"

    arms = [o for o in bpy.data.objects if o.type == "ARMATURE"]
    assert len(arms) == 1, f"Expected 1 armature, found {len(arms)}"
    arm = arms[0]

    # 1. Verify hierarchy & bone count
    expected_parents = expected["parents"]
    actual_bones = set(arm.data.bones.keys())
    for name, parent in expected_parents.items():
        if name not in actual_bones:
            # Blender FBX importer drops leaf bones unless ignore_leaf_bones=False (default False keeps them)
            raise AssertionError(f"Missing bone in imported FBX: {name}")
        actual_parent = arm.data.bones[name].parent.name if arm.data.bones[name].parent else ""
        assert actual_parent == parent, f"Parent mismatch for {name}: {actual_parent!r} != {parent!r}"

    # 2. Verify rest pose joint positions (meters)
    max_rest_err_mm = 0.0
    for name, fbx_cm in expected["rest_world_cm"].items():
        if name not in arm.data.bones:
            continue
        exp_m = _fbx_cm_to_blender_m(fbx_cm)
        bl_head = arm.matrix_world @ arm.data.bones[name].head_local
        err_mm = math.sqrt(sum((bl_head[i] - exp_m[i]) ** 2 for i in range(3))) * 1000.0
        max_rest_err_mm = max(max_rest_err_mm, err_mm)
        assert err_mm < 0.2, f"Rest pose mismatch on {name}: {err_mm:.4f} mm (bl={tuple(bl_head)}, exp={exp_m})"

    # 3. Verify animated per-frame world joint positions against MMD ground truth
    scene = bpy.context.scene
    depsgraph = bpy.context.evaluated_depsgraph_get()
    max_anim_err_mm = 0.0
    worst = ""
    for f_str, bone_map in expected["frames_world_cm"].items():
        frame = int(f_str)
        scene.frame_set(frame)
        depsgraph.update()
        eval_arm = arm.evaluated_get(depsgraph)
        for name, fbx_cm in bone_map.items():
            exp_m = _fbx_cm_to_blender_m(fbx_cm)
            pb = eval_arm.pose.bones[name]
            bl_pos = eval_arm.matrix_world @ pb.head
            err_mm = math.sqrt(sum((bl_pos[i] - exp_m[i]) ** 2 for i in range(3))) * 1000.0
            if err_mm > max_anim_err_mm:
                max_anim_err_mm = err_mm
                worst = f"frame {frame} {name}"
            assert err_mm < 0.5, (
                f"Animated pose mismatch at frame {frame} {name}: {err_mm:.4f} mm "
                f"(bl={tuple(bl_pos)}, exp={exp_m})"
            )

    print(
        f"BLENDER VERIFY PASS: {len(arm.data.bones)} bones, "
        f"max_rest_err={max_rest_err_mm:.4f} mm, "
        f"max_anim_err={max_anim_err_mm:.4f} mm (worst: {worst})"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
