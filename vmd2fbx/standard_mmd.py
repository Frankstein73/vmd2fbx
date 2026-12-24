"""Built-in standard MMD humanoid skeleton (standard + semi-standard bones).

Constructed directly from the Mixamo T-Pose bone lengths (at 1 MMD unit = 8 cm) with
standard MMD A-pose arms (default 35 degrees down from horizontal) so that every limb
length matches the target Mixamo skeleton 1:1.

Includes all standard & widely used semi-standard MMD bones:
  - 全ての親 -> センター -> グルーブ -> 腰 -> 下半身 / 上半身 -> 上半身2 -> 上半身3 -> 首 -> 頭
  - 両目, 左目, 右目
  - 肩P -> 肩 -> 腕 -> 腕捩 (fixed axis) -> ひじ -> 手捩 (fixed axis) -> 手首 -> all 5 fingers
  - 足 -> ひざ (X-axis IK limit) -> 足首 -> つま先
  - 足IK親 -> 足IK (40 iters) -> つま先IK (3 iters)
  - 足D / ひざD / 足首D (post-IK rotation append from 足/ひざ/足首) -> 足先EX
"""
from __future__ import annotations

import math
from typing import Dict, List, Tuple

from .math3d import Vec3, mat3_rot_z_rh, mat3_vec, vec3_normalize
from .mixamo import MIXAMO_BY_NAME, MMD_TO_CM
from .mmd_solver import (
    BF_APPEND_ROT,
    BF_FIXED_AXIS,
    BF_IK,
    BF_MOVABLE,
    BF_VISIBLE,
    BoneSpec,
    IkLinkSpec,
    IkSpec,
    MmdSolver,
)

DEFAULT_ARM_ANGLE_DEG: float = 35.0


def _fbx_cm_to_mmd(p: Vec3) -> Vec3:
    """Convert FBX world cm (RH: +X Left, +Y Up, +Z Front) to MMD units (LH: +X Left, +Y Up, -Z Front)."""
    inv = 1.0 / MMD_TO_CM
    return (p[0] * inv, p[1] * inv, -p[2] * inv)


def build_standard_mmd_skeleton(arm_angle_deg: float = DEFAULT_ARM_ANGLE_DEG) -> Tuple[List[BoneSpec], List[IkSpec], Dict[str, str]]:
    """Build the standard MMD skeleton specs, IK chains, and common bone-name aliases."""
    bones: List[BoneSpec] = []
    idx: Dict[str, int] = {}

    def add(
        name: str,
        parent: str,
        rest: Vec3,
        flags: int = BF_VISIBLE,
        layer: int = 0,
        append_parent: str = "",
        append_ratio: float = 0.0,
        fixed_axis: Vec3 | None = None,
    ) -> int:
        i = len(bones)
        p_idx = idx[parent] if parent else -1
        ap_idx = idx[append_parent] if append_parent else -1
        bones.append(
            BoneSpec(
                name=name,
                parent=p_idx,
                rest=rest,
                flags=flags,
                layer=layer,
                append_parent=ap_idx,
                append_ratio=append_ratio,
                fixed_axis=fixed_axis,
            )
        )
        idx[name] = i
        return i

    def mx_mmd(name: str) -> Vec3:
        return _fbx_cm_to_mmd(MIXAMO_BY_NAME[name].rest_world)

    # Rotate an arm-chain Mixamo T-Pose world position into MMD A-Pose around the shoulder/arm pivot
    arm_rad = math.radians(arm_angle_deg)

    def arm_apose_mmd(mx_name: str, side: str) -> Vec3:
        s = 1.0 if side == "L" else -1.0
        mx_side = "Left" if side == "L" else "Right"
        pivot = MIXAMO_BY_NAME[f"mixamorig:{mx_side}Arm"].rest_world
        pt = MIXAMO_BY_NAME[mx_name].rest_world
        rel = (pt[0] - pivot[0], pt[1] - pivot[1], pt[2] - pivot[2])
        # Left (+X) rotates -arm_rad around Z (drops toward -Y); Right (-X) rotates +arm_rad around Z
        r_mat = mat3_rot_z_rh(-s * arm_rad)
        rot_rel = mat3_vec(r_mat, rel)
        posed_fbx = (pivot[0] + rot_rel[0], pivot[1] + rot_rel[1], pivot[2] + rot_rel[2])
        return _fbx_cm_to_mmd(posed_fbx)

    # 1. Root & center hierarchy
    add("全ての親", "", (0.0, 0.0, 0.0), BF_VISIBLE | BF_MOVABLE)
    add("センター", "全ての親", (0.0, 8.0, 0.0), BF_VISIBLE | BF_MOVABLE)
    add("グルーブ", "センター", (0.0, 8.2, 0.0), BF_VISIBLE | BF_MOVABLE)
    add("腰", "グルーブ", mx_mmd("mixamorig:Hips"), BF_VISIBLE | BF_MOVABLE)

    # 2. Spine & head
    add("上半身", "腰", mx_mmd("mixamorig:Spine"), BF_VISIBLE)
    add("上半身2", "上半身", mx_mmd("mixamorig:Spine1"), BF_VISIBLE)
    add("上半身3", "上半身2", mx_mmd("mixamorig:Spine2"), BF_VISIBLE)
    add("首", "上半身3", mx_mmd("mixamorig:Neck"), BF_VISIBLE)
    add("頭", "首", mx_mmd("mixamorig:Head"), BF_VISIBLE)
    head_pos = mx_mmd("mixamorig:Head")
    add("両目", "頭", (0.0, head_pos[1] + 1.1, head_pos[2] - 0.8), BF_VISIBLE)
    add("左目", "頭", (0.4, head_pos[1] + 1.1, head_pos[2] - 0.8), BF_VISIBLE | BF_APPEND_ROT, append_parent="両目", append_ratio=1.0)
    add("右目", "頭", (-0.4, head_pos[1] + 1.1, head_pos[2] - 0.8), BF_VISIBLE | BF_APPEND_ROT, append_parent="両目", append_ratio=1.0)

    # 3. Shoulders, arms, twist bones, hands, fingers
    for side, mx_side, jp_side in (("L", "Left", "左"), ("R", "Right", "右")):
        sh_pos = mx_mmd(f"mixamorig:{mx_side}Shoulder")
        arm_pos = arm_apose_mmd(f"mixamorig:{mx_side}Arm", side)
        elbow_pos = arm_apose_mmd(f"mixamorig:{mx_side}ForeArm", side)
        wrist_pos = arm_apose_mmd(f"mixamorig:{mx_side}Hand", side)

        arm_axis = vec3_normalize((elbow_pos[0] - arm_pos[0], elbow_pos[1] - arm_pos[1], elbow_pos[2] - arm_pos[2]))
        fore_axis = vec3_normalize((wrist_pos[0] - elbow_pos[0], wrist_pos[1] - elbow_pos[1], wrist_pos[2] - elbow_pos[2]))

        arm_twist_pos = (
            (arm_pos[0] + elbow_pos[0]) * 0.5,
            (arm_pos[1] + elbow_pos[1]) * 0.5,
            (arm_pos[2] + elbow_pos[2]) * 0.5,
        )
        hand_twist_pos = (
            (elbow_pos[0] + wrist_pos[0]) * 0.5,
            (elbow_pos[1] + wrist_pos[1]) * 0.5,
            (elbow_pos[2] + wrist_pos[2]) * 0.5,
        )

        add(f"{jp_side}肩P", "上半身3", sh_pos, BF_VISIBLE)
        add(f"{jp_side}肩", f"{jp_side}肩P", sh_pos, BF_VISIBLE)
        add(f"{jp_side}肩C", f"{jp_side}肩", arm_pos, BF_APPEND_ROT, append_parent=f"{jp_side}肩P", append_ratio=-1.0)
        add(f"{jp_side}腕", f"{jp_side}肩C", arm_pos, BF_VISIBLE)
        add(f"{jp_side}腕捩", f"{jp_side}腕", arm_twist_pos, BF_VISIBLE | BF_FIXED_AXIS, fixed_axis=arm_axis)
        add(f"{jp_side}ひじ", f"{jp_side}腕捩", elbow_pos, BF_VISIBLE)
        add(f"{jp_side}手捩", f"{jp_side}ひじ", hand_twist_pos, BF_VISIBLE | BF_FIXED_AXIS, fixed_axis=fore_axis)
        add(f"{jp_side}手首", f"{jp_side}手捩", wrist_pos, BF_VISIBLE)

        hand_mx = f"mixamorig:{mx_side}Hand"
        add(f"{jp_side}親指0", f"{jp_side}手首", arm_apose_mmd(f"{hand_mx}Thumb1", side), BF_VISIBLE)
        add(f"{jp_side}親指1", f"{jp_side}親指0", arm_apose_mmd(f"{hand_mx}Thumb2", side), BF_VISIBLE)
        add(f"{jp_side}親指2", f"{jp_side}親指1", arm_apose_mmd(f"{hand_mx}Thumb3", side), BF_VISIBLE)
        add(f"{jp_side}親指先", f"{jp_side}親指2", arm_apose_mmd(f"{hand_mx}Thumb4", side), 0)

        for fname, jp_f in (("Index", "人指"), ("Middle", "中指"), ("Ring", "薬指"), ("Pinky", "小指")):
            add(f"{jp_side}{jp_f}1", f"{jp_side}手首", arm_apose_mmd(f"{hand_mx}{fname}1", side), BF_VISIBLE)
            add(f"{jp_side}{jp_f}2", f"{jp_side}{jp_f}1", arm_apose_mmd(f"{hand_mx}{fname}2", side), BF_VISIBLE)
            add(f"{jp_side}{jp_f}3", f"{jp_side}{jp_f}2", arm_apose_mmd(f"{hand_mx}{fname}3", side), BF_VISIBLE)
            add(f"{jp_side}{jp_f}先", f"{jp_side}{jp_f}3", arm_apose_mmd(f"{hand_mx}{fname}4", side), 0)

    # 4. Lower body & IK leg chains
    add("下半身", "腰", mx_mmd("mixamorig:Hips"), BF_VISIBLE)

    for side, mx_side, jp_side in (("L", "Left", "左"), ("R", "Right", "右")):
        leg_pos = mx_mmd(f"mixamorig:{mx_side}UpLeg")
        knee_pos = mx_mmd(f"mixamorig:{mx_side}Leg")
        ankle_pos = mx_mmd(f"mixamorig:{mx_side}Foot")
        toe_pos = mx_mmd(f"mixamorig:{mx_side}Toe_End")

        add(f"腰キャンセル{jp_side}", "下半身", leg_pos, BF_APPEND_ROT, append_parent="腰", append_ratio=-1.0)
        add(f"{jp_side}足", f"腰キャンセル{jp_side}", leg_pos, BF_VISIBLE)
        add(f"{jp_side}ひざ", f"{jp_side}足", knee_pos, BF_VISIBLE)
        add(f"{jp_side}足首", f"{jp_side}ひざ", ankle_pos, BF_VISIBLE)
        add(f"{jp_side}つま先", f"{jp_side}足首", toe_pos, 0)

    # 5. IK targets (leg IK + toe IK)
    iks: List[IkSpec] = []
    for side, mx_side, jp_side in (("L", "Left", "左"), ("R", "Right", "右")):
        ankle_pos = mx_mmd(f"mixamorig:{mx_side}Foot")
        toe_pos = mx_mmd(f"mixamorig:{mx_side}Toe_End")

        add(f"{jp_side}足IK親", "全ての親", ankle_pos, BF_VISIBLE | BF_MOVABLE)
        leg_ik_idx = add(f"{jp_side}足IK", f"{jp_side}足IK親", ankle_pos, BF_VISIBLE | BF_MOVABLE | BF_IK)
        toe_ik_idx = add(f"{jp_side}つま先IK", f"{jp_side}足IK", toe_pos, BF_VISIBLE | BF_MOVABLE | BF_IK)

        iks.append(
            IkSpec(
                ik_bone=leg_ik_idx,
                target=idx[f"{jp_side}足首"],
                iterations=40,
                limit_angle=2.0,
                links=[
                    IkLinkSpec(
                        bone=idx[f"{jp_side}ひざ"],
                        has_limit=True,
                        lim_min=(-math.pi, 0.0, 0.0),
                        lim_max=(-0.008726646259971648, 0.0, 0.0),  # -0.5 deg (standard MMD knee limit)
                    ),
                    IkLinkSpec(
                        bone=idx[f"{jp_side}足"],
                        has_limit=False,
                    ),
                ],
            )
        )
        iks.append(
            IkSpec(
                ik_bone=toe_ik_idx,
                target=idx[f"{jp_side}つま先"],
                iterations=3,
                limit_angle=4.0,
                links=[
                    IkLinkSpec(
                        bone=idx[f"{jp_side}足首"],
                        has_limit=False,
                    ),
                ],
            )
        )

    # 6. Semi-standard leg D-bones (post-IK rotation append from IK links) + 足先EX
    for side, mx_side, jp_side in (("L", "Left", "左"), ("R", "Right", "右")):
        leg_pos = mx_mmd(f"mixamorig:{mx_side}UpLeg")
        knee_pos = mx_mmd(f"mixamorig:{mx_side}Leg")
        ankle_pos = mx_mmd(f"mixamorig:{mx_side}Foot")
        toe_ex_pos = mx_mmd(f"mixamorig:{mx_side}ToeBase")

        add(f"{jp_side}足D", f"腰キャンセル{jp_side}", leg_pos, BF_VISIBLE | BF_APPEND_ROT, append_parent=f"{jp_side}足", append_ratio=1.0)
        add(f"{jp_side}ひざD", f"{jp_side}足D", knee_pos, BF_VISIBLE | BF_APPEND_ROT, append_parent=f"{jp_side}ひざ", append_ratio=1.0)
        add(f"{jp_side}足首D", f"{jp_side}ひざD", ankle_pos, BF_VISIBLE | BF_APPEND_ROT, append_parent=f"{jp_side}足首", append_ratio=1.0)
        add(f"{jp_side}足先EX", f"{jp_side}足首D", toe_ex_pos, BF_VISIBLE)

    # Common VMD Japanese bone-name aliases
    aliases: Dict[str, str] = {}
    for jp_side in ("左", "右"):
        aliases[f"{jp_side}腕ねじり"] = f"{jp_side}腕捩"
        aliases[f"{jp_side}手ねじり"] = f"{jp_side}手捩"
        aliases[f"{jp_side}肘"] = f"{jp_side}ひじ"
        aliases[f"{jp_side}膝"] = f"{jp_side}ひざ"
        aliases[f"{jp_side}足ＩＫ"] = f"{jp_side}足IK"
        aliases[f"{jp_side}つま先ＩＫ"] = f"{jp_side}つま先IK"
        aliases[f"{jp_side}足ＩＫ親"] = f"{jp_side}足IK親"
        for i in (1, 2, 3):
            aliases[f"{jp_side}人差指{i}"] = f"{jp_side}人指{i}"

    return bones, iks, aliases


def create_standard_solver(arm_angle_deg: float = DEFAULT_ARM_ANGLE_DEG) -> MmdSolver:
    bones, iks, aliases = build_standard_mmd_skeleton(arm_angle_deg=arm_angle_deg)
    return MmdSolver(bones, iks, aliases=aliases)
