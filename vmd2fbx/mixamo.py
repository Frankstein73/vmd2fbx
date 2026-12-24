"""Standard Mixamo T-Pose humanoid skeleton definition (65 bones, cm, RH Y-up +Z front).

Bone naming follows Mixamo's canonical `mixamorig:*` convention (recognized out of the box
by Unity Humanoid, Unreal Engine IK Rig / Mixamo presets, Blender, and Maya).

All joints have identity rest rotation (PreRotation = 0) in T-Pose:
  +X = character's Left
  +Y = Up
  +Z = character's Front
  1 unit = 1 cm (total height = 160 cm, matching 20.0 MMD units at 8 cm/unit).
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, List, Tuple

Vec3 = Tuple[float, float, float]

# MMD unit -> FBX centimeters scale factor (1 MMD unit = 8 cm, standard mmd_tools ratio)
MMD_TO_CM: float = 8.0


@dataclass(frozen=True)
class MixamoBone:
    name: str
    parent: str  # "" for root (mixamorig:Hips)
    rest_world: Vec3  # World position in cm (RH, +X=Left, +Y=Up, +Z=Front)
    mmd_source: str  # MMD bone name to read world orientation from ("" for leaf tip bones)
    side: str = ""  # "L", "R", or "" (used for arm A->T rest-pose alignment)
    is_arm_chain: bool = False  # True for Arm, ForeArm, Hand, and all finger bones


def _build_mixamo_bones() -> List[MixamoBone]:
    bones: List[MixamoBone] = []

    def add(name: str, parent: str, pos: Vec3, mmd_source: str, side: str = "", arm_chain: bool = False) -> None:
        bones.append(MixamoBone(name, parent, pos, mmd_source, side, arm_chain))

    # Core spine & head
    add("mixamorig:Hips", "", (0.0, 84.0, 0.0), "下半身")
    add("mixamorig:Spine", "mixamorig:Hips", (0.0, 88.0, 0.0), "上半身")
    add("mixamorig:Spine1", "mixamorig:Spine", (0.0, 99.2, 0.0), "上半身2")
    add("mixamorig:Spine2", "mixamorig:Spine1", (0.0, 112.0, 0.0), "上半身3")
    add("mixamorig:Neck", "mixamorig:Spine2", (0.0, 124.8, 0.0), "首")
    add("mixamorig:Head", "mixamorig:Neck", (0.0, 132.8, 0.0), "頭")
    add("mixamorig:HeadTop_End", "mixamorig:Head", (0.0, 160.0, 0.0), "")

    # Arms & hands (symmetric, T-pose horizontal along +/-X, palm down -Y, thumb forward +Z)
    for side, s, mx_side, jp_side in (("L", 1.0, "Left", "左"), ("R", -1.0, "Right", "右")):
        sh = f"mixamorig:{mx_side}Shoulder"
        arm = f"mixamorig:{mx_side}Arm"
        fa = f"mixamorig:{mx_side}ForeArm"
        hand = f"mixamorig:{mx_side}Hand"

        add(sh, "mixamorig:Spine2", (s * 4.0, 120.0, 0.0), f"{jp_side}肩", side, False)
        add(arm, sh, (s * 12.8, 120.0, 0.0), f"{jp_side}腕捩", side, True)
        add(fa, arm, (s * 35.2, 120.0, 0.0), f"{jp_side}手捩", side, True)
        add(hand, fa, (s * 56.0, 120.0, 0.0), f"{jp_side}手首", side, True)

        hx, hy, hz = s * 56.0, 120.0, 0.0

        # Thumb (親指0 -> Thumb1, 親指1 -> Thumb2, 親指2 -> Thumb3, tip -> Thumb4)
        add(f"{hand}Thumb1", hand, (hx + s * 2.4, hy - 1.0, hz + 2.4), f"{jp_side}親指0", side, True)
        add(f"{hand}Thumb2", f"{hand}Thumb1", (hx + s * 4.8, hy - 1.6, hz + 4.4), f"{jp_side}親指1", side, True)
        add(f"{hand}Thumb3", f"{hand}Thumb2", (hx + s * 6.8, hy - 2.0, hz + 6.0), f"{jp_side}親指2", side, True)
        add(f"{hand}Thumb4", f"{hand}Thumb3", (hx + s * 8.4, hy - 2.2, hz + 7.2), "", side, True)

        # Index / Middle / Ring / Pinky
        finger_specs = [
            ("Index", "人指", 2.4, (7.2, 10.0, 12.0, 13.6)),
            ("Middle", "中指", 0.8, (7.6, 10.8, 13.0, 14.8)),
            ("Ring", "薬指", -0.8, (7.2, 10.0, 12.0, 13.6)),
            ("Pinky", "小指", -2.4, (6.4, 8.6, 10.2, 11.4)),
        ]
        for fname, jp_f, fz, xs in finger_specs:
            add(f"{hand}{fname}1", hand, (hx + s * xs[0], hy, hz + fz), f"{jp_side}{jp_f}1", side, True)
            add(f"{hand}{fname}2", f"{hand}{fname}1", (hx + s * xs[1], hy, hz + fz), f"{jp_side}{jp_f}2", side, True)
            add(f"{hand}{fname}3", f"{hand}{fname}2", (hx + s * xs[2], hy, hz + fz), f"{jp_side}{jp_f}3", side, True)
            add(f"{hand}{fname}4", f"{hand}{fname}3", (hx + s * xs[3], hy, hz + fz), "", side, True)

    # Legs & feet
    for side, s, mx_side, jp_side in (("L", 1.0, "Left", "左"), ("R", -1.0, "Right", "右")):
        up = f"mixamorig:{mx_side}UpLeg"
        leg = f"mixamorig:{mx_side}Leg"
        foot = f"mixamorig:{mx_side}Foot"
        toe = f"mixamorig:{mx_side}ToeBase"
        toe_end = f"mixamorig:{mx_side}Toe_End"

        add(up, "mixamorig:Hips", (s * 7.6, 80.0, 0.0), f"{jp_side}足D", side, False)
        add(leg, up, (s * 7.6, 44.0, 1.2), f"{jp_side}ひざD", side, False)
        add(foot, leg, (s * 7.6, 8.0, 0.0), f"{jp_side}足首D", side, False)
        add(toe, foot, (s * 7.6, 2.0, 8.0), f"{jp_side}足先EX", side, False)
        add(toe_end, toe, (s * 7.6, 0.0, 14.4), "", side, False)

    return bones


MIXAMO_BONES: List[MixamoBone] = _build_mixamo_bones()
MIXAMO_BY_NAME: Dict[str, MixamoBone] = {b.name: b for b in MIXAMO_BONES}
MIXAMO_INDEX: Dict[str, int] = {b.name: i for i, b in enumerate(MIXAMO_BONES)}


def local_rest_translation(bone: MixamoBone) -> Vec3:
    """Local translation offset from parent in Mixamo T-Pose (cm)."""
    if not bone.parent:
        return bone.rest_world
    p = MIXAMO_BY_NAME[bone.parent].rest_world
    return (
        bone.rest_world[0] - p[0],
        bone.rest_world[1] - p[1],
        bone.rest_world[2] - p[2],
    )
