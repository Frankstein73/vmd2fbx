"""Retarget MMD-evaluated FK poses onto the Mixamo T-Pose humanoid skeleton.

Mathematical basis:
  - MMD bone skinning matrix `out` (row-major LH) gives the bind-to-posed world rotation delta:
        dW_mmd = D * (out_3x3)^T * D,   D = diag(1, 1, -1)
    which is a proper right-handed column-vector rotation in Mixamo FBX space (+X Left, +Y Up, +Z Front).
  - For bones whose MMD rest pose matches Mixamo T-Pose (spine, head, shoulders, legs):
        dW_mixamo = dW_mmd
  - For arm-chain bones (Arm, ForeArm, Hand, and all 5 fingers), MMD rest pose is A-pose rotated
    by Q_arm = Rz(-arm_angle) (Left) or Rz(+arm_angle) (Right) relative to Mixamo T-Pose:
        dW_mixamo = dW_mmd * Q_arm
    so identity VMD rotation puts Mixamo into exact A-pose, and raising the arm by +arm_angle
    puts Mixamo into exact T-pose (0 deg).
  - Since every Mixamo bone has identity rest world rotation (PreRotation = 0), local rotation is:
        R_local(bone) = dW_mixamo(parent)^T * dW_mixamo(bone)
    which telescopes across the entire hierarchy with zero accumulated error.
  - Hips world translation is taken directly from MMD's evaluated 下半身 world position (which
    already includes 全ての親, センター, グルーブ, 腰, and 下半身), converted to FBX cm.
"""
from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Dict, List, Optional, Tuple

from .math3d import (
    MAT3_IDENTITY,
    Mat3,
    Vec3,
    mat3_mul,
    mat3_rot_z_rh,
    mat3_to_euler_xyz_rh,
    mat3_transpose,
    mat3_vec,
    mmd_skin_rot_to_fbx_mat3,
)
from .mixamo import MIXAMO_BONES, MIXAMO_INDEX, MMD_TO_CM, MixamoBone, local_rest_translation
from .standard_mmd import DEFAULT_ARM_ANGLE_DEG, create_standard_solver
from .vmd import VmdMotion


@dataclass
class BakedMixamoAnimation:
    """Baked per-frame FK animation ready for FBX export."""
    fps: float
    start_frame: int
    end_frame: int
    # Per-frame Hips Lcl Translation in cm: length = end_frame - start_frame + 1
    hips_translations: List[Vec3]
    # bone_name -> per-frame Lcl Rotation in degrees (FBX eOrderXYZ)
    bone_rotations_deg: Dict[str, List[Vec3]]
    # Stats for CLI reporting
    matched_tracks: int
    unmatched_bones: List[str]
    ground_offset_cm: float = 0.0


def _foot_floor_y_cm(hips_pos: Vec3, world_rot: List[Mat3]) -> float:
    """Compute the lowest foot-sole contact height (cm) from Mixamo FK transforms.

    Evaluates heel bottom (Foot + R_foot * (0, -foot_rest_y, 0)), ball bottom
    (ToeBase + R_toe * (0, -toe_rest_y, 0)), and Toe_End for both legs.
    """
    best = float("inf")
    for side in ("Left", "Right"):
        px, py, pz = hips_pos
        for bname in (
            f"mixamorig:{side}UpLeg",
            f"mixamorig:{side}Leg",
            f"mixamorig:{side}Foot",
            f"mixamorig:{side}ToeBase",
            f"mixamorig:{side}Toe_End",
        ):
            bi = MIXAMO_INDEX[bname]
            mb = MIXAMO_BONES[bi]
            pi = MIXAMO_INDEX[mb.parent]
            off = local_rest_translation(mb)
            rx, ry, rz = mat3_vec(world_rot[pi], off)
            px, py, pz = px + rx, py + ry, pz + rz
            if bname.endswith("Foot"):
                # Heel sole directly beneath ankle in rest pose (rest_world[1] == 8.0 cm)
                _, hy, _ = mat3_vec(world_rot[bi], (0.0, -mb.rest_world[1], 0.0))
                if py + hy < best:
                    best = py + hy
            elif bname.endswith("ToeBase"):
                # Ball of foot beneath ToeBase in rest pose (rest_world[1] == 2.0 cm)
                _, by, _ = mat3_vec(world_rot[bi], (0.0, -mb.rest_world[1], 0.0))
                if py + by < best:
                    best = py + by
            elif bname.endswith("Toe_End"):
                if py < best:
                    best = py
    return best


def bake_vmd_to_mixamo(
    motion: VmdMotion,
    *,
    start_frame: int = 0,
    end_frame: Optional[int] = None,
    fps: float = 30.0,
    arm_angle_deg: float = DEFAULT_ARM_ANGLE_DEG,
    auto_ground: bool = False,
) -> BakedMixamoAnimation:
    """Evaluate a VMD using the exact MMD 9.32 FK/IK/append solver and retarget every frame
    onto the standard Mixamo T-Pose humanoid skeleton."""
    solver = create_standard_solver(arm_angle_deg=arm_angle_deg)
    matched, unmatched = solver.load_motion(motion)

    if end_frame is None:
        end_frame = max(start_frame, motion.max_frame)
    if end_frame < start_frame:
        raise ValueError(f"end_frame ({end_frame}) must be >= start_frame ({start_frame})")

    # Precompute MMD bone indices and A->T rest offset matrices for each Mixamo bone
    arm_rad = math.radians(arm_angle_deg)
    q_arm_l = mat3_rot_z_rh(-arm_rad)
    q_arm_r = mat3_rot_z_rh(arm_rad)

    mmd_idx: List[int] = []
    parent_idx: List[int] = []
    rest_offset: List[Mat3] = []
    animated_bones: List[Tuple[int, MixamoBone]] = []

    for i, mb in enumerate(MIXAMO_BONES):
        mi = solver.resolve_bone_index(mb.mmd_source) if mb.mmd_source else -1
        mmd_idx.append(mi)
        parent_idx.append(MIXAMO_INDEX[mb.parent] if mb.parent else -1)
        if mb.is_arm_chain:
            rest_offset.append(q_arm_l if mb.side == "L" else q_arm_r)
        else:
            rest_offset.append(MAT3_IDENTITY)
        if mi >= 0:
            animated_bones.append((i, mb))

    hips_mmd_idx = solver.resolve_bone_index("下半身")
    num_bones = len(MIXAMO_BONES)
    num_frames = end_frame - start_frame + 1

    hips_translations: List[Vec3] = []
    bone_rotations_deg: Dict[str, List[Vec3]] = {mb.name: [] for _, mb in animated_bones}
    floor_ys: List[float] = []
    prev_euler: Dict[int, Vec3] = {}

    rad2deg = 180.0 / math.pi
    scale_fps = 30.0 / fps

    for f_idx in range(num_frames):
        mmd_frame = (start_frame + f_idx) * scale_fps
        solver.evaluate(mmd_frame)

        # 1. Hips world position (MMD -> FBX cm: x*8, y*8, -z*8)
        hx, hy, hz = solver.bone_world_position(hips_mmd_idx)
        hips_cm = (hx * MMD_TO_CM, hy * MMD_TO_CM, -hz * MMD_TO_CM)
        hips_translations.append(hips_cm)

        # 2. Target Mixamo world delta rotations (parent is always earlier in MIXAMO_BONES)
        world_rot: List[Mat3] = [MAT3_IDENTITY] * num_bones
        for i in range(num_bones):
            mi = mmd_idx[i]
            if mi >= 0:
                dw_mmd = mmd_skin_rot_to_fbx_mat3(solver.bone_skin_matrix(mi))
                off = rest_offset[i]
                world_rot[i] = dw_mmd if off is MAT3_IDENTITY else mat3_mul(dw_mmd, off)
            else:
                pi = parent_idx[i]
                world_rot[i] = world_rot[pi] if pi >= 0 else MAT3_IDENTITY

        if auto_ground:
            floor_ys.append(_foot_floor_y_cm(hips_cm, world_rot))

        # 3. Local rotation R_local = W_parent^T * W_bone -> unwrapped FBX Euler XYZ (degrees)
        for i, mb in animated_bones:
            pi = parent_idx[i]
            if pi >= 0:
                r_local = mat3_mul(mat3_transpose(world_rot[pi]), world_rot[i])
            else:
                r_local = world_rot[i]
            eul = mat3_to_euler_xyz_rh(r_local, prev_euler.get(i))
            prev_euler[i] = eul
            bone_rotations_deg[mb.name].append((eul[0] * rad2deg, eul[1] * rad2deg, eul[2] * rad2deg))

    ground_offset_cm = 0.0
    if auto_ground and floor_ys:
        floor_ys.sort()
        q_idx = int((len(floor_ys) - 1) * 0.02)
        ground_offset_cm = -floor_ys[q_idx]
        if ground_offset_cm != 0.0:
            hips_translations = [(x, y + ground_offset_cm, z) for (x, y, z) in hips_translations]

    return BakedMixamoAnimation(
        fps=fps,
        start_frame=start_frame,
        end_frame=end_frame,
        hips_translations=hips_translations,
        bone_rotations_deg=bone_rotations_deg,
        matched_tracks=matched,
        unmatched_bones=unmatched,
        ground_offset_cm=ground_offset_cm,
    )
