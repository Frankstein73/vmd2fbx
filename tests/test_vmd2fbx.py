"""Comprehensive test suite for vmd2fbx (VMD parser, MMD solver, Mixamo retargeting, FBX writer)."""
from __future__ import annotations

import math
import struct
import tempfile
import unittest
from pathlib import Path
from typing import Dict, List, Sequence, Tuple

from vmd2fbx import convert_vmd_to_fbx, load_vmd
from vmd2fbx.fbx_writer import build_fbx_bytes
from vmd2fbx.math3d import (
    MAT3_IDENTITY,
    Mat3,
    Vec3,
    bezier_mmd,
    mat3_from_euler_xyz_rh,
    mat3_mul,
    mat3_to_euler_xyz_rh,
    mat3_vec,
    mmd_skin_rot_to_fbx_mat3,
    quat_from_mat4,
    mat4_rot_x,
    mat4_rot_y,
    mat4_rot_z,
)
from vmd2fbx.mixamo import MIXAMO_BONES, MIXAMO_BY_NAME, MIXAMO_INDEX, MMD_TO_CM, local_rest_translation
from vmd2fbx.retarget import BakedMixamoAnimation, bake_vmd_to_mixamo
from vmd2fbx.standard_mmd import DEFAULT_ARM_ANGLE_DEG, create_standard_solver
from vmd2fbx.vmd import load_vmd_bytes


def _pack_vmd(
    bone_keys: Sequence[Tuple[str, int, Vec3, Tuple[float, float, float, float], Tuple[int, ...]]],
    ik_frames: Sequence[Tuple[int, Dict[str, bool]]] = (),
    model_name: str = "StandardMMD",
    version: int = 2,
) -> bytes:
    """Build a valid binary VMD file in memory for testing."""
    parts: List[bytes] = []
    if version == 2:
        parts.append(b"Vocaloid Motion Data 0002".ljust(30, b"\x00"))
        parts.append(model_name.encode("cp932")[:20].ljust(20, b"\x00"))
    else:
        parts.append(b"Vocaloid Motion Data file".ljust(30, b"\x00"))
        parts.append(model_name.encode("cp932")[:10].ljust(10, b"\x00"))

    parts.append(struct.pack("<I", len(bone_keys)))
    for name, frame, pos, rot, ip16 in bone_keys:
        name_b = name.encode("cp932")[:15].ljust(15, b"\x00")
        ip64 = struct.pack("<16b", *ip16) + bytes(48)
        parts.append(
            struct.pack(
                "<15sI7f64s",
                name_b,
                frame,
                pos[0], pos[1], pos[2],
                rot[0], rot[1], rot[2], rot[3],
                ip64,
            )
        )

    # 0 morphs, 0 camera, 0 light, 0 shadow
    parts.append(struct.pack("<IIII", 0, 0, 0, 0))

    # Show / IK section
    parts.append(struct.pack("<I", len(ik_frames)))
    for frame, ik_map in ik_frames:
        parts.append(struct.pack("<IBI", frame, 1, len(ik_map)))
        for ik_name, en in ik_map.items():
            parts.append(struct.pack("<20sB", ik_name.encode("cp932")[:20].ljust(20, b"\x00"), 1 if en else 0))

    return b"".join(parts)


_LIN_IP = (20, 20, 20, 20, 20, 20, 20, 20, 107, 107, 107, 107, 107, 107, 107, 107)
_EASE_IP = (64, 64, 64, 64, 0, 0, 0, 0, 64, 64, 64, 64, 127, 127, 127, 127)


def _mmd_quat_x(deg: float) -> Tuple[float, float, float, float]:
    return quat_from_mat4(mat4_rot_x(math.radians(deg)))


def _mmd_quat_y(deg: float) -> Tuple[float, float, float, float]:
    return quat_from_mat4(mat4_rot_y(math.radians(deg)))


def _mmd_quat_z(deg: float) -> Tuple[float, float, float, float]:
    return quat_from_mat4(mat4_rot_z(math.radians(deg)))


def _fk_eval_mixamo_frame(anim: BakedMixamoAnimation, frame_idx: int) -> Tuple[Dict[str, Vec3], Dict[str, Mat3]]:
    """Forward-kinematics evaluator of the Mixamo output (mirrors FBX eOrderXYZ + PreRotation=0)."""
    world_pos: Dict[str, Vec3] = {}
    world_rot: Dict[str, Mat3] = {}
    deg2rad = math.pi / 180.0
    for mb in MIXAMO_BONES:
        if not mb.parent:
            t = anim.hips_translations[frame_idx]
            rx, ry, rz = anim.bone_rotations_deg[mb.name][frame_idx]
            r = mat3_from_euler_xyz_rh(rx * deg2rad, ry * deg2rad, rz * deg2rad)
            world_pos[mb.name] = t
            world_rot[mb.name] = r
        else:
            p_pos = world_pos[mb.parent]
            p_rot = world_rot[mb.parent]
            off = local_rest_translation(mb)
            ro = mat3_vec(p_rot, off)
            world_pos[mb.name] = (p_pos[0] + ro[0], p_pos[1] + ro[1], p_pos[2] + ro[2])
            if mb.name in anim.bone_rotations_deg:
                rx, ry, rz = anim.bone_rotations_deg[mb.name][frame_idx]
                r_loc = mat3_from_euler_xyz_rh(rx * deg2rad, ry * deg2rad, rz * deg2rad)
                world_rot[mb.name] = mat3_mul(p_rot, r_loc)
            else:
                world_rot[mb.name] = p_rot
    return world_pos, world_rot


def _dist(a: Vec3, b: Vec3) -> float:
    return math.sqrt((a[0] - b[0]) ** 2 + (a[1] - b[1]) ** 2 + (a[2] - b[2]) ** 2)


def _mat3_err(a: Mat3, b: Mat3) -> float:
    return max(abs(x - y) for x, y in zip(a, b))


class TestVmdParser(unittest.TestCase):
    def test_vmd_v2_and_v1_roundtrip(self) -> None:
        raw2 = _pack_vmd(
            [
                ("センター", 10, (1.0, 2.0, -3.0), (0.0, 0.0, 0.0, 1.0), _EASE_IP),
                ("センター", 0, (0.0, 0.0, 0.0), (0.0, 0.0, 0.0, 1.0), _LIN_IP),
                ("左腕", 5, (0.0, 0.0, 0.0), _mmd_quat_z(35.0), _LIN_IP),
            ],
            ik_frames=[(0, {"左足IK": True}), (8, {"左足IK": False})],
            version=2,
        )
        m2 = load_vmd_bytes(raw2)
        self.assertEqual(m2.max_frame, 10)
        self.assertEqual([k.frame for k in m2.bone_tracks["センター"]], [0, 10])
        self.assertEqual(m2.ik_tracks["左足IK"], [(0, True), (8, False)])

        raw1 = _pack_vmd([("上半身", 3, (0.0, 0.0, 0.0), _mmd_quat_y(20.0), _LIN_IP)], version=1)
        m1 = load_vmd_bytes(raw1)
        self.assertEqual(m1.max_frame, 3)
        self.assertIn("上半身", m1.bone_tracks)


class TestMathAndSolver(unittest.TestCase):
    def test_euler_xyz_roundtrip(self) -> None:
        for degs in [(0, 0, 0), (30, -45, 60), (-120, 80, 150), (10, 90, 20), (-25, -90, 40)]:
            rx, ry, rz = [math.radians(d) for d in degs]
            m = mat3_from_euler_xyz_rh(rx, ry, rz)
            ex, ey, ez = mat3_to_euler_xyz_rh(m)
            m2 = mat3_from_euler_xyz_rh(ex, ey, ez)
            self.assertLess(_mat3_err(m, m2), 1e-6, f"Failed for {degs}")

    def test_bezier_linear_and_ease(self) -> None:
        self.assertAlmostEqual(bezier_mmd(20, 20, 107, 107, 0.5), 0.5, places=6)
        v_low = bezier_mmd(64, 0, 64, 127, 0.25)
        v_mid = bezier_mmd(64, 0, 64, 127, 0.5)
        v_high = bezier_mmd(64, 0, 64, 127, 0.75)
        self.assertLess(v_low, 0.25)
        self.assertAlmostEqual(v_mid, 0.494, places=2)
        self.assertGreater(v_high, 0.75)

    def test_leg_ik_squat_keeps_feet_planted(self) -> None:
        raw = _pack_vmd([
            ("センター", 0, (0.0, 0.0, 0.0), (0.0, 0.0, 0.0, 1.0), _LIN_IP),
            ("センター", 10, (0.0, -2.5, 0.0), (0.0, 0.0, 0.0, 1.0), _LIN_IP),
        ])
        motion = load_vmd_bytes(raw)
        solver = create_standard_solver()
        solver.load_motion(motion)

        ankle_l = solver.resolve_bone_index("左足首")
        knee_l = solver.resolve_bone_index("左ひざ")
        ankle_d_l = solver.resolve_bone_index("左足首D")
        rest_ankle = solver.bones[ankle_l].rest

        solver.evaluate(10.0)
        posed_ankle = solver.bone_world_position(ankle_l)
        posed_knee = solver.bone_world_position(knee_l)
        posed_ankle_d = solver.bone_world_position(ankle_d_l)

        # Ankle must stay planted at the IK target (within MMD's ~0.002-unit / 0.16 mm CCD tolerance)
        self.assertLess(_dist(posed_ankle, rest_ankle), 5e-3)
        # D-bone (post-IK append) must coincide with the solved IK leg
        self.assertLess(_dist(posed_ankle_d, posed_ankle), 1e-4)
        # Knee must bend forward (in MMD, forward is -Z)
        self.assertLess(posed_knee[2], solver.bones[knee_l].rest[2] - 1.0)


class TestRetargetingExactness(unittest.TestCase):
    def test_rest_and_tpose_arm_alignment(self) -> None:
        # Frame 0: identity VMD -> Mixamo should be in exact A-Pose (-35 deg L, +35 deg R)
        # Frame 10: VMD raises LeftArm +35 deg & RightArm -35 deg -> Mixamo should be in exact T-Pose (0 deg)
        raw = _pack_vmd([
            ("左腕", 0, (0.0, 0.0, 0.0), (0.0, 0.0, 0.0, 1.0), _LIN_IP),
            ("左腕", 10, (0.0, 0.0, 0.0), _mmd_quat_z(DEFAULT_ARM_ANGLE_DEG), _LIN_IP),
            ("右腕", 0, (0.0, 0.0, 0.0), (0.0, 0.0, 0.0, 1.0), _LIN_IP),
            ("右腕", 10, (0.0, 0.0, 0.0), _mmd_quat_z(-DEFAULT_ARM_ANGLE_DEG), _LIN_IP),
        ])
        anim = bake_vmd_to_mixamo(load_vmd_bytes(raw), end_frame=10)

        # Frame 0: Mixamo arms at -35 / +35 around Z, forearms/hands at 0
        self.assertAlmostEqual(anim.bone_rotations_deg["mixamorig:LeftArm"][0][2], -DEFAULT_ARM_ANGLE_DEG, places=4)
        self.assertAlmostEqual(anim.bone_rotations_deg["mixamorig:RightArm"][0][2], DEFAULT_ARM_ANGLE_DEG, places=4)
        self.assertAlmostEqual(anim.bone_rotations_deg["mixamorig:LeftForeArm"][0][2], 0.0, places=4)

        # Frame 10: Mixamo arms at exact 0 deg (T-Pose)
        for c in range(3):
            self.assertAlmostEqual(anim.bone_rotations_deg["mixamorig:LeftArm"][10][c], 0.0, places=4)
            self.assertAlmostEqual(anim.bone_rotations_deg["mixamorig:RightArm"][10][c], 0.0, places=4)

    def test_full_body_world_positions_match_mmd_exactly(self) -> None:
        """Complex dance pose with root move, squat IK, lower/upper decoupling, arm twist, elbow bend, fingers."""
        raw = _pack_vmd(
            [
                ("全ての親", 0, (0.0, 0.0, 0.0), (0.0, 0.0, 0.0, 1.0), _LIN_IP),
                ("全ての親", 20, (2.0, 0.0, -3.0), _mmd_quat_y(30.0), _EASE_IP),
                ("センター", 0, (0.0, 0.0, 0.0), (0.0, 0.0, 0.0, 1.0), _LIN_IP),
                ("センター", 10, (0.5, -2.0, -0.5), _mmd_quat_y(-15.0), _EASE_IP),
                ("センター", 20, (0.0, -1.0, 0.0), (0.0, 0.0, 0.0, 1.0), _EASE_IP),
                ("下半身", 10, (0.0, 0.0, 0.0), _mmd_quat_y(25.0), _LIN_IP),
                ("上半身", 10, (0.0, 0.0, 0.0), _mmd_quat_x(15.0), _LIN_IP),
                ("上半身2", 10, (0.0, 0.0, 0.0), _mmd_quat_z(-10.0), _LIN_IP),
                ("首", 10, (0.0, 0.0, 0.0), _mmd_quat_y(-20.0), _LIN_IP),
                ("頭", 10, (0.0, 0.0, 0.0), _mmd_quat_x(-10.0), _LIN_IP),
                ("左肩", 10, (0.0, 0.0, 0.0), _mmd_quat_z(12.0), _LIN_IP),
                ("左腕", 10, (0.0, 0.0, 0.0), _mmd_quat_z(45.0), _LIN_IP),
                ("左腕捩", 10, (0.0, 0.0, 0.0), _mmd_quat_x(30.0), _LIN_IP),
                ("左ひじ", 10, (0.0, 0.0, 0.0), _mmd_quat_y(-80.0), _LIN_IP),
                ("左手捩", 10, (0.0, 0.0, 0.0), _mmd_quat_x(25.0), _LIN_IP),
                ("左手首", 10, (0.0, 0.0, 0.0), _mmd_quat_z(-20.0), _LIN_IP),
                ("左人指1", 10, (0.0, 0.0, 0.0), _mmd_quat_z(-45.0), _LIN_IP),
                ("左人指2", 10, (0.0, 0.0, 0.0), _mmd_quat_z(-60.0), _LIN_IP),
                ("左足IK", 10, (0.5, 1.5, -2.0), _mmd_quat_x(20.0), _EASE_IP),
                ("右足IK", 10, (-0.3, 0.0, 0.5), (0.0, 0.0, 0.0, 1.0), _LIN_IP),
            ],
            ik_frames=[(0, {"左足IK": True, "右足IK": True, "左つま先IK": True, "右つま先IK": True})],
        )
        motion = load_vmd_bytes(raw)
        solver = create_standard_solver()
        solver.load_motion(motion)
        anim = bake_vmd_to_mixamo(motion, end_frame=20)

        # Verify every single Mixamo bone's world position matches the MMD evaluated joint position!
        check_pairs = [
            ("mixamorig:Hips", "下半身"),
            ("mixamorig:Spine", "上半身"),
            ("mixamorig:Spine1", "上半身2"),
            ("mixamorig:Spine2", "上半身3"),
            ("mixamorig:Neck", "首"),
            ("mixamorig:Head", "頭"),
            ("mixamorig:LeftShoulder", "左肩"),
            ("mixamorig:LeftArm", "左腕"),
            ("mixamorig:LeftForeArm", "左ひじ"),
            ("mixamorig:LeftHand", "左手首"),
            ("mixamorig:LeftHandIndex1", "左人指1"),
            ("mixamorig:LeftHandIndex2", "左人指2"),
            ("mixamorig:LeftHandIndex3", "左人指3"),
            ("mixamorig:LeftUpLeg", "左足D"),
            ("mixamorig:LeftLeg", "左ひざD"),
            ("mixamorig:LeftFoot", "左足首D"),
            ("mixamorig:LeftToeBase", "左足先EX"),
            ("mixamorig:RightUpLeg", "右足D"),
            ("mixamorig:RightLeg", "右ひざD"),
            ("mixamorig:RightFoot", "右足首D"),
        ]
        max_pos_err_cm = 0.0
        for f in (0, 5, 10, 15, 20):
            solver.evaluate(float(f))
            mx_pos, _ = _fk_eval_mixamo_frame(anim, f)
            for mx_name, mmd_name in check_pairs:
                mp = solver.bone_world_position(solver.resolve_bone_index(mmd_name))
                expected_fbx = (mp[0] * MMD_TO_CM, mp[1] * MMD_TO_CM, -mp[2] * MMD_TO_CM)
                err = _dist(mx_pos[mx_name], expected_fbx)
                max_pos_err_cm = max(max_pos_err_cm, err)
                self.assertLess(err, 1e-3, f"Frame {f} {mx_name} vs {mmd_name}: err={err:.6f} cm")

    def test_fullwidth_names_and_shoulder_p_cancel(self) -> None:
        """Full-width VMD names (Tda-style ０１２３/ＩＫ) and 肩P/肩C semi-standard cancel bones."""
        raw = _pack_vmd(
            [
                ("左肩P", 10, (0.0, 0.0, 0.0), _mmd_quat_z(25.0), _LIN_IP),
                ("左人指１", 10, (0.0, 0.0, 0.0), _mmd_quat_z(-40.0), _LIN_IP),
                ("左親指０", 10, (0.0, 0.0, 0.0), _mmd_quat_y(20.0), _LIN_IP),
                ("左足ＩＫ", 10, (0.0, 1.0, -1.0), (0.0, 0.0, 0.0, 1.0), _LIN_IP),
            ],
            ik_frames=[(0, {"左足ＩＫ": True})],
        )
        motion = load_vmd_bytes(raw)
        solver = create_standard_solver()
        matched, unmatched = solver.load_motion(motion)
        self.assertEqual(matched, 4)
        self.assertEqual(unmatched, [])

        # With 肩P rotated +25 deg and 肩C canceling -1.0x 肩P, 左腕 world rotation must remain identity
        solver.evaluate(10.0)
        arm_mat = mmd_skin_rot_to_fbx_mat3(solver.bone_skin_matrix(solver.resolve_bone_index("左腕")))
        self.assertLess(_mat3_err(arm_mat, MAT3_IDENTITY), 1e-5)
        # Meanwhile 左腕's world position MUST have moved up due to 左肩P rotating around the shoulder pivot
        arm_rest = solver.bones[solver.resolve_bone_index("左腕")].rest
        arm_posed = solver.bone_world_position(solver.resolve_bone_index("左腕"))
        self.assertGreater(arm_posed[1], arm_rest[1] + 0.3)

    def test_auto_ground_global_offset_preserves_rotations_and_jumps(self) -> None:
        """--auto-ground shifts Hips Y by a single global constant without altering rotations or jump delta."""
        # Lift entire character by +0.75 MMD units (+6.0 cm) via 全ての親, plus a jump on frames 10..15
        raw = _pack_vmd([
            ("全ての親", 0, (0.0, 0.75, 0.0), (0.0, 0.0, 0.0, 1.0), _LIN_IP),
            ("全ての親", 20, (0.0, 0.75, 0.0), (0.0, 0.0, 0.0, 1.0), _LIN_IP),
            ("センター", 0, (0.0, 0.0, 0.0), (0.0, 0.0, 0.0, 1.0), _LIN_IP),
            ("センター", 10, (0.0, 2.0, 0.0), (0.0, 0.0, 0.0, 1.0), _LIN_IP),
            ("センター", 20, (0.0, 0.0, 0.0), (0.0, 0.0, 0.0, 1.0), _LIN_IP),
            ("左足IK", 0, (0.0, 0.0, 0.0), (0.0, 0.0, 0.0, 1.0), _LIN_IP),
            ("左足IK", 10, (0.0, 2.0, 0.0), (0.0, 0.0, 0.0, 1.0), _LIN_IP),
            ("左足IK", 20, (0.0, 0.0, 0.0), (0.0, 0.0, 0.0, 1.0), _LIN_IP),
            ("右足IK", 0, (0.0, 0.0, 0.0), (0.0, 0.0, 0.0, 1.0), _LIN_IP),
            ("右足IK", 10, (0.0, 2.0, 0.0), (0.0, 0.0, 0.0, 1.0), _LIN_IP),
            ("右足IK", 20, (0.0, 0.0, 0.0), (0.0, 0.0, 0.0, 1.0), _LIN_IP),
        ])
        motion = load_vmd_bytes(raw)
        base = bake_vmd_to_mixamo(motion, end_frame=20, auto_ground=False)
        grounded = bake_vmd_to_mixamo(motion, end_frame=20, auto_ground=True)

        # Global shift must be ~ -6.0 cm
        self.assertAlmostEqual(grounded.ground_offset_cm, -6.0, places=3)
        # All bone rotations must be bit-identical
        self.assertEqual(base.bone_rotations_deg, grounded.bone_rotations_deg)
        # Relative jump height (frame 10 - frame 0) must be completely preserved (+16.0 cm)
        base_jump = base.hips_translations[10][1] - base.hips_translations[0][1]
        grd_jump = grounded.hips_translations[10][1] - grounded.hips_translations[0][1]
        self.assertAlmostEqual(base_jump, grd_jump, places=5)
        # Frame 0 Toe_End should now sit right on Y = 0
        pos0, _ = _fk_eval_mixamo_frame(grounded, 0)
        self.assertAlmostEqual(pos0["mixamorig:LeftToe_End"][1], 0.0, places=3)

    def test_fbx_binary_export_end_to_end(self) -> None:
        raw = _pack_vmd([
            ("センター", 0, (0.0, 0.0, 0.0), (0.0, 0.0, 0.0, 1.0), _LIN_IP),
            ("センター", 15, (0.0, -1.5, -1.0), (0.0, 0.0, 0.0, 1.0), _EASE_IP),
            ("左腕", 15, (0.0, 0.0, 0.0), _mmd_quat_z(35.0), _LIN_IP),
        ])
        with tempfile.TemporaryDirectory() as td:
            vmd_p = Path(td) / "sample.vmd"
            fbx_p = Path(td) / "sample.fbx"
            vmd_p.write_bytes(raw)
            anim = convert_vmd_to_fbx(vmd_p, fbx_p)
            data = fbx_p.read_bytes()
            self.assertTrue(data.startswith(b"Kaydara FBX Binary  \x00\x1a\x00"))
            self.assertEqual(struct.unpack_from("<I", data, 23)[0], 7400)
            self.assertGreater(len(data), 10000)
            self.assertEqual(anim.end_frame, 15)


if __name__ == "__main__":
    unittest.main()
