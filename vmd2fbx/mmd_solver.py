"""Exact MMD 9.32 FK / IK / Append / Deform-Layer bone solver.

Reimplements MikuMikuDance 9.32's bone evaluation pipeline without physics:
  - VMD keyframe registration (default frame-0 key, fixed-axis projection,
    bone-type translation filtering)
  - MMD frame time rounding & 1/1000 quantization
  - 12-step binary-search Bezier interpolation & MMD slerp
  - Deform layers with parent propagation and IK-link child +1 promotion
  - Append (付与) rotation (with MMD's q^r 3.14 wrap) and translation
  - CCD IK solver with convergence early-exit, half-iteration single-axis
    shortcut, unit-angle * 0.25 scaling & iteration count adjustment,
    and Euler 88-degree clamp + limit reflection
  - Post-IK recomputation of IK-dependent append bones (e.g. D-bones)
"""
from __future__ import annotations

import bisect
import math
import unicodedata
from dataclasses import dataclass, field
from typing import Dict, List, Optional, Sequence, Tuple

from .math3d import (
    MAT4_IDENTITY,
    QUAT_IDENTITY,
    Mat4,
    Quat,
    Vec3,
    bezier_mmd,
    mat4_from_quat,
    mat4_local_trs,
    mat4_mul,
    mat4_rot_x,
    mat4_rot_y,
    mat4_rot_z,
    quat_from_mat4,
    quat_mul,
    quat_normalize,
    quat_power_mmd,
    slerp_mmd,
    transform_point,
    vec3_normalize,
)
from .vmd import VmdBoneKey, VmdMotion

# Bone flags (matching PMX / MMD)
BF_MOVABLE = 0x0004
BF_VISIBLE = 0x0008
BF_IK = 0x0020
BF_APPEND_ROT = 0x0100
BF_APPEND_MOVE = 0x0200
BF_FIXED_AXIS = 0x0400
BF_AFTER_PHYSICS = 0x1000

# MMD internal bone types
BT_ROTATE = 0
BT_MOVE = 1
BT_IK = 2
BT_IK_LINK = 4
BT_IK_TARGET = 6
BT_INVISIBLE = 7
BT_AXIS = 8

_LINEAR_IP16 = (20, 20, 20, 20, 20, 20, 20, 20, 107, 107, 107, 107, 107, 107, 107, 107)
_LIM88 = 1.5358890295028687
_HALF_PI_MMD = 1.5707960


@dataclass
class BoneSpec:
    name: str
    parent: int = -1
    rest: Vec3 = (0.0, 0.0, 0.0)
    flags: int = BF_VISIBLE
    layer: int = 0
    append_parent: int = -1
    append_ratio: float = 0.0
    fixed_axis: Optional[Vec3] = None


@dataclass
class IkLinkSpec:
    bone: int
    has_limit: bool = False
    lim_min: Vec3 = (0.0, 0.0, 0.0)
    lim_max: Vec3 = (0.0, 0.0, 0.0)


@dataclass
class IkSpec:
    ik_bone: int
    target: int
    iterations: int
    limit_angle: float
    links: List[IkLinkSpec] = field(default_factory=list)


class _BoneState:
    __slots__ = (
        "name", "parent", "rest", "flags", "layer", "type",
        "append_parent", "append_ratio", "axis",
        "has_limit", "lim_min", "lim_max", "post_ik", "after_physics",
        "anim_t", "anim_q", "t", "q", "ikq", "ik_done",
        "local", "world", "prot", "out",
    )

    def __init__(self, spec: BoneSpec) -> None:
        self.name: str = spec.name
        self.parent: int = spec.parent
        self.rest: Vec3 = spec.rest
        self.flags: int = spec.flags
        self.layer: int = spec.layer
        self.type: int = BT_ROTATE
        self.append_parent: int = spec.append_parent
        self.append_ratio: float = spec.append_ratio
        self.axis: Vec3 = vec3_normalize(spec.fixed_axis) if (spec.fixed_axis and (spec.flags & BF_FIXED_AXIS)) else (0.0, 0.0, 0.0)
        self.has_limit: bool = False
        self.lim_min: Vec3 = (0.0, 0.0, 0.0)
        self.lim_max: Vec3 = (0.0, 0.0, 0.0)
        self.post_ik: bool = False
        self.after_physics: bool = bool(spec.flags & BF_AFTER_PHYSICS)

        self.anim_t: Vec3 = (0.0, 0.0, 0.0)
        self.anim_q: Quat = QUAT_IDENTITY
        self.t: Vec3 = (0.0, 0.0, 0.0)
        self.q: Quat = QUAT_IDENTITY
        self.ikq: Quat = QUAT_IDENTITY
        self.ik_done: bool = False
        self.local: Mat4 = MAT4_IDENTITY
        self.world: Mat4 = MAT4_IDENTITY
        self.prot: Mat4 = MAT4_IDENTITY
        self.out: Mat4 = MAT4_IDENTITY


class _IkEntry:
    __slots__ = ("ik_bone", "target", "links", "iterations", "unit", "enabled")

    def __init__(self, ik_bone: int, target: int, links: List[int], iterations: int, unit: float) -> None:
        self.ik_bone = ik_bone
        self.target = target
        self.links = links
        self.iterations = iterations
        self.unit = unit
        self.enabled = True


def _limit_reflect(a: float, mn: float, mx: float, late: bool) -> float:
    if a < mn:
        a = mn * 2.0 - a
        if mx < a or late:
            a = mn
    if mx < a:
        a = mx * 2.0 - a
        if a < mn or late:
            a = mx
    return a


class MmdSolver:
    """MMD 9.32-faithful static (no-physics) FK/IK/append bone solver."""

    def __init__(
        self,
        bone_specs: Sequence[BoneSpec],
        ik_specs: Sequence[IkSpec],
        aliases: Optional[Dict[str, str]] = None,
    ) -> None:
        n = len(bone_specs)
        self.bones: List[_BoneState] = [_BoneState(s) for s in bone_specs]
        self.name_to_idx: Dict[str, int] = {b.name: i for i, b in enumerate(self.bones)}
        self._nfkc_to_idx: Dict[str, int] = {unicodedata.normalize("NFKC", b.name): i for i, b in enumerate(self.bones)}
        self.aliases: Dict[str, str] = (
            {unicodedata.normalize("NFKC", k): unicodedata.normalize("NFKC", v) for k, v in aliases.items()}
            if aliases
            else {}
        )

        # Assign bone types (mirrors mmdrt_model::finalize)
        for b in self.bones:
            b.type = BT_ROTATE
            if b.flags & BF_MOVABLE:
                b.type = BT_MOVE
            if b.flags & BF_FIXED_AXIS:
                b.type = BT_AXIS
            if not (b.flags & BF_VISIBLE):
                b.type = BT_INVISIBLE
            if b.parent < -1 or b.parent >= n:
                b.parent = -1
            if not (b.flags & (BF_APPEND_ROT | BF_APPEND_MOVE)) or b.append_parent < 0 or b.append_parent >= n:
                b.append_parent = -1

        self.iks: List[_IkEntry] = []
        for spec in ik_specs:
            if spec.target < 0 or spec.target >= n or spec.ik_bone < 0 or spec.ik_bone >= n:
                continue
            iters = spec.iterations & 0xFFFF
            unit = spec.limit_angle * 0.25
            if unit != 0.0:
                f = 3.1415920257568359 / unit
                if f > 360.0:
                    f = 360.0
                if iters < int(f):
                    iters = int(f)
            links: List[int] = []
            for lk in spec.links:
                if 0 <= lk.bone < n:
                    links.append(lk.bone)
                    if lk.has_limit:
                        lb = self.bones[lk.bone]
                        lb.has_limit = True
                        lb.lim_min = lk.lim_min
                        lb.lim_max = lk.lim_max
            entry = _IkEntry(spec.ik_bone, spec.target, links, iters, unit)
            self.iks.append(entry)
            self.bones[entry.ik_bone].type = BT_IK
            self.bones[entry.target].type = BT_IK_TARGET
            for lb_idx in entry.links:
                self.bones[lb_idx].type = BT_IK_LINK

        self.ik_of_bone: List[int] = [-1] * n
        for k, entry in enumerate(self.iks):
            self.ik_of_bone[entry.ik_bone] = k

        self.max_layer: int = max((b.layer for b in self.bones), default=0)
        for i in range(n):
            b = self.bones[i]
            b.post_ik = False
            p = b.parent
            if p >= 0 and self.bones[p].post_ik:
                b.post_ik = True
                continue
            is_append = bool(b.flags & (BF_APPEND_ROT | BF_APPEND_MOVE))
            if is_append and b.append_parent >= 0 and self.bones[b.append_parent].type == BT_IK_LINK:
                b.post_ik = True
            elif p >= 0:
                if b.layer < self.bones[p].layer:
                    b.layer = self.bones[p].layer
                pt = self.bones[p].type
                if (pt == BT_IK_LINK or pt == BT_IK_TARGET) and b.type != BT_IK_TARGET and b.type != BT_IK_LINK:
                    b.layer += 1
                    if b.layer > self.max_layer:
                        self.max_layer = b.layer

        # Pre-group bone indices by (after_physics, layer) for fast per-frame updates
        self._stage_layers: Dict[Tuple[bool, int], Tuple[List[int], List[int], List[int], List[int], List[int]]] = {}
        for ap in (False, True):
            for layer in range(self.max_layer + 1):
                pass_a = [i for i, b in enumerate(self.bones) if b.after_physics == ap and b.layer == layer and b.post_ik]
                pass_b = [i for i, b in enumerate(self.bones) if b.after_physics == ap and b.layer == layer and not b.post_ik]
                pass_c = [i for i, b in enumerate(self.bones) if b.after_physics == ap and b.layer == layer]
                pass_d = [k for k, e in enumerate(self.iks) if self.bones[e.ik_bone].after_physics == ap and self.bones[e.ik_bone].layer == layer]
                pass_e = [i for i, b in enumerate(self.bones) if b.after_physics == ap and b.layer == layer and b.type != BT_IK_LINK and b.post_ik]
                self._stage_layers[(ap, layer)] = (pass_a, pass_b, pass_c, pass_d, pass_e)

        # Animation tracks
        self._bone_frames: List[List[int]] = [[] for _ in range(n)]
        self._bone_keys: List[List[VmdBoneKey]] = [[] for _ in range(n)]
        self._ik_frames: List[List[int]] = [[] for _ in range(n)]
        self._ik_vals: List[List[bool]] = [[] for _ in range(n)]

    def resolve_bone_index(self, name: str) -> int:
        idx = self.name_to_idx.get(name)
        if idx is not None:
            return idx
        norm = unicodedata.normalize("NFKC", name)
        idx = self._nfkc_to_idx.get(norm)
        if idx is not None:
            return idx
        alias = self.aliases.get(norm)
        if alias is not None:
            return self._nfkc_to_idx.get(alias, -1)
        return -1

    def load_motion(self, motion: VmdMotion) -> Tuple[int, List[str]]:
        """Load VMD bone and IK tracks with MMD 9.32 registration rules.

        Returns (matched_track_count, list_of_unmatched_bone_names).
        """
        n = len(self.bones)
        self._bone_frames = [[] for _ in range(n)]
        self._bone_keys = [[] for _ in range(n)]
        self._ik_frames = [[] for _ in range(n)]
        self._ik_vals = [[] for _ in range(n)]
        for b in self.bones:
            b.anim_t = (0.0, 0.0, 0.0)
            b.anim_q = QUAT_IDENTITY
        for e in self.iks:
            e.enabled = True

        matched = 0
        unmatched: List[str] = []

        # Process canonical names after aliases? Track which indices are already loaded
        # so exact bone names take precedence over aliases.
        exact_loaded: set[int] = set()
        ordered_items = sorted(
            motion.bone_tracks.items(),
            key=lambda kv: 0 if kv[0] in self.name_to_idx else 1,
        )
        for vmd_name, raw_keys in ordered_items:
            idx = self.resolve_bone_index(vmd_name)
            if idx < 0:
                unmatched.append(vmd_name)
                continue
            if idx in exact_loaded:
                continue
            if vmd_name in self.name_to_idx:
                exact_loaded.add(idx)

            self._set_bone_track(idx, raw_keys)
            matched += 1

        for ik_name, raw_ik in motion.ik_tracks.items():
            idx = self.resolve_bone_index(ik_name)
            if idx < 0 or self.ik_of_bone[idx] < 0:
                continue
            frames: List[int] = []
            vals: List[bool] = []
            if not raw_ik or raw_ik[0][0] != 0:
                frames.append(0)
                vals.append(True)
            for f, en in raw_ik:
                frames.append(f)
                vals.append(en)
            self._ik_frames[idx] = frames
            self._ik_vals[idx] = vals

        return matched, unmatched

    def _set_bone_track(self, idx: int, raw_keys: Sequence[VmdBoneKey]) -> None:
        b = self.bones[idx]
        keep_pos = b.type == BT_ROTATE or b.type == BT_MOVE or b.type == BT_IK
        project = ((b.flags & BF_FIXED_AXIS) != 0 and b.type == BT_IK_LINK) or b.type == BT_AXIS

        frames: List[int] = []
        keys: List[VmdBoneKey] = []
        if not raw_keys or raw_keys[0].frame != 0:
            frames.append(0)
            keys.append(VmdBoneKey(0, (0.0, 0.0, 0.0), QUAT_IDENTITY, _LINEAR_IP16))

        ax_x, ax_y, ax_z = b.axis
        ax_len = math.sqrt(ax_x * ax_x + ax_y * ax_y + ax_z * ax_z)

        for rk in raw_keys:
            pos = rk.pos if keep_pos else (0.0, 0.0, 0.0)
            qx, qy, qz, qw = rk.rot
            if project:
                # MMD fixed-axis projection on key registration
                w = qw if math.isfinite(qw) else 1.0
                if w * w <= 1.0:
                    s = math.sqrt(1.0 - w * w)
                else:
                    w = 1.0
                    s = 0.0
                l1 = math.sqrt(qx * qx + qy * qy + qz * qz)
                if l1 > 0.0 and ax_len > 0.0:
                    if (qx * ax_x + qy * ax_y + qz * ax_z) / (l1 * ax_len) < 0.0:
                        s = -s
                q = quat_normalize((s * ax_x, s * ax_y, s * ax_z, w))
            else:
                q = (qx, qy, qz, qw)
            frames.append(rk.frame)
            keys.append(VmdBoneKey(rk.frame, pos, q, rk.ip))

        self._bone_frames[idx] = frames
        self._bone_keys[idx] = keys

    def _animate(self, frame: float) -> None:
        # MMD time rounding & 1/1000 quantization
        f = (frame / 30.0) * 30.0
        s = f * 1000.0
        fi = int(s)
        if s - float(fi) >= 0.5:
            f = float(fi + 1) / 1000.0

        bones = self.bones
        for i, b in enumerate(bones):
            frames = self._bone_frames[i]
            if not frames:
                b.anim_t = (0.0, 0.0, 0.0)
                b.anim_q = QUAT_IDENTITY
                continue
            keys = self._bone_keys[i]
            lo = bisect.bisect_right(frames, f)
            ia = lo - 1 if lo > 0 else 0
            ka = keys[ia]
            if float(ka.frame) == f or ia + 1 >= len(keys):
                b.anim_q = ka.rot
                b.anim_t = ka.pos
                continue
            kb = keys[ia + 1]
            g = (f - float(ka.frame)) / float(kb.frame - ka.frame)
            ip = kb.ip
            wr = bezier_mmd(ip[3], ip[7], ip[11], ip[15], g)
            b.anim_q = slerp_mmd(ka.rot, kb.rot, wr)

            if b.type == BT_AXIS or b.type < BT_INVISIBLE:
                ax, ay, az = ka.pos
                bx, by, bz = kb.pos
                dx = bx - ax
                dy = by - ay
                dz = bz - az
                tx = ax if dx == 0.0 else bezier_mmd(ip[0], ip[4], ip[8], ip[12], g) * dx + ax
                ty = ay if dy == 0.0 else bezier_mmd(ip[1], ip[5], ip[9], ip[13], g) * dy + ay
                tz = az if dz == 0.0 else bezier_mmd(ip[2], ip[6], ip[10], ip[14], g) * dz + az
                b.anim_t = (tx, ty, tz)

        for i in range(len(bones)):
            ik_idx = self.ik_of_bone[i]
            if ik_idx < 0:
                continue
            frames = self._ik_frames[i]
            if not frames:
                continue
            lo = bisect.bisect_right(frames, f)
            ia = lo - 1 if lo > 0 else 0
            self.iks[ik_idx].enabled = self._ik_vals[i][ia]

    def _build_local(self, b: _BoneState, add_translation: bool) -> None:
        q = b.q
        if (b.flags & BF_APPEND_ROT) and b.append_parent >= 0:
            aq = quat_from_mat4(self.bones[b.append_parent].local)
            p = quat_power_mmd(aq, b.append_ratio)
            q = quat_mul(p, q)  # append first, then own rotation

        r = mat4_from_quat(q)
        tx, ty, tz = b.t
        if (b.flags & BF_APPEND_MOVE) and b.append_parent >= 0:
            pt = self.bones[b.append_parent].t
            atx = b.append_ratio * pt[0]
            aty = b.append_ratio * pt[1]
            atz = b.append_ratio * pt[2]
            total_t = (tx + atx, ty + aty, tz + atz)
            if add_translation:
                b.t = total_t
        else:
            total_t = (tx, ty, tz)

        b.local = mat4_local_trs(b.rest, r, total_t)

    def _build_world(self, b: _BoneState) -> None:
        if b.parent >= 0:
            p = self.bones[b.parent]
            pw = p.world
            b.world = mat4_mul(b.local, pw)
            b.prot = (
                pw[0], pw[1], pw[2], 0.0,
                pw[4], pw[5], pw[6], 0.0,
                pw[8], pw[9], pw[10], 0.0,
                0.0,   0.0,   0.0,   1.0,
            )
        else:
            b.world = b.local
            b.prot = MAT4_IDENTITY
        b.out = b.world

    def _solve_ik(self, e: _IkEntry) -> None:
        if not e.links:
            return
        bones = self.bones
        I = bones[e.ik_bone]
        T = bones[e.target]
        ikx, iky, ikz = transform_point(I.rest, I.world)

        # Target local rebuilt from raw animated pose (append ignored, as in MMD)
        T.local = mat4_local_trs(T.rest, mat4_from_quat(T.q), T.t)

        iters = e.iterations
        half = iters >> 1
        nl = len(e.links)
        unit = e.unit

        for it in range(iters):
            stop = False
            late = it >= half
            for k in range(nl):
                L = bones[e.links[k]]
                tx, ty, tz = transform_point(T.rest, T.world)
                lx, ly, lz = transform_point(L.rest, L.world)
                v1x, v1y, v1z = vec3_normalize((lx - tx, ly - ty, lz - tz))
                v2x, v2y, v2z = vec3_normalize((lx - ikx, ly - iky, lz - ikz))
                dx, dy, dz = v1x - v2x, v1y - v2y, v1z - v2z
                if dx * dx + dy * dy + dz * dz < 1.0000000116860974e-07:
                    stop = True
                    break

                # Cross product (v1 x v2) matching mmdrt.cpp
                axx = v2z * v1y - v2y * v1z
                axy = v2x * v1z - v2z * v1x
                axz = v2y * v1x - v2x * v1y
                pr = L.prot
                s = 1.0

                def _general() -> Tuple[float, float, float, float]:
                    ga = (
                        axy * pr[1] + axx * pr[0] + axz * pr[2],
                        axy * pr[5] + axx * pr[4] + axz * pr[6],
                        axy * pr[9] + axx * pr[8] + axz * pr[10],
                    )
                    if L.flags & BF_FIXED_AXIS:
                        an = vec3_normalize(ga)
                        sv = an[0] * L.axis[0] + an[1] * L.axis[1] + an[2] * L.axis[2]
                        return L.axis[0], L.axis[1], L.axis[2], sv
                    na = vec3_normalize(ga)
                    return na[0], na[1], na[2], 1.0

                mn = L.lim_min
                mx = L.lim_max
                if not L.has_limit or late:
                    ax0, ax1, ax2, s = _general()
                elif mn[1] == 0.0 and mx[1] == 0.0 and mn[2] == 0.0 and mx[2] == 0.0:
                    d_ax = axy * pr[1] + axx * pr[0] + axz * pr[2]
                    ax0, ax1, ax2 = (-1.0 if d_ax < 0.0 else 1.0), 0.0, 0.0
                elif math.isnan(mn[0]):
                    ax0, ax1, ax2, s = _general()
                elif mn[0] == 0.0 and mx[0] == 0.0 and mn[2] == 0.0 and mx[2] == 0.0:
                    d_ax = axy * pr[5] + axx * pr[4] + axz * pr[6]
                    ax0, ax1, ax2 = 0.0, (-1.0 if d_ax < 0.0 else 1.0), 0.0
                elif mn[0] == 0.0 and mx[0] == 0.0 and mn[1] == 0.0 and mx[1] == 0.0:
                    d_ax = axy * pr[9] + axx * pr[8] + axz * pr[10]
                    ax0, ax1, ax2 = 0.0, 0.0, (-1.0 if d_ax < 0.0 else 1.0)
                else:
                    ax0, ax1, ax2, s = _general()

                dot = v2y * v1y + v2x * v1x + v2z * v1z
                if dot > 1.0:
                    dot = 1.0
                elif dot < -1.0:
                    dot = -1.0
                h = math.acos(dot) * 0.5 * s
                cap = float(k + 1) * unit
                if h >= 0.0:
                    cap *= 2.0
                    if h > cap:
                        h = cap
                else:
                    cap *= -2.0
                    if h < cap:
                        h = cap
                sh = math.sin(h)
                dq = (ax0 * sh, ax1 * sh, ax2 * sh, math.cos(h))
                L.ikq = quat_mul(L.ikq, dq)
                if it == 0:
                    L.ikq = quat_mul(L.q, L.ikq)
                L.ik_done = True

                R = mat4_from_quat(L.ikq)
                if L.has_limit:
                    if mn[0] <= -_HALF_PI_MMD or _HALF_PI_MMD <= mx[0]:
                        if mn[1] <= -_HALF_PI_MMD or _HALF_PI_MMD <= mx[1]:
                            rz = math.asin(max(-1.0, min(1.0, -R[4])))
                            if abs(rz) > _LIM88:
                                rz = -_LIM88 if rz < 0.0 else _LIM88
                            c = math.cos(rz)
                            rx = math.atan2(R[6] / c, R[5] / c)
                            ry = math.atan2(R[8] / c, R[0] / c)
                            rx = _limit_reflect(rx, mn[0], mx[0], late)
                            ry = _limit_reflect(ry, mn[1], mx[1], late)
                            rz = _limit_reflect(rz, mn[2], mx[2], late)
                            R = mat4_mul(mat4_mul(mat4_rot_y(ry), mat4_rot_z(rz)), mat4_rot_x(rx))
                        else:
                            ry = math.asin(max(-1.0, min(1.0, -R[2])))
                            if abs(ry) > _LIM88:
                                ry = -_LIM88 if ry < 0.0 else _LIM88
                            c = math.cos(ry)
                            rx = math.atan2(R[6] / c, R[10] / c)
                            rz = math.atan2(R[1] / c, R[0] / c)
                            rx = _limit_reflect(rx, mn[0], mx[0], late)
                            ry = _limit_reflect(ry, mn[1], mx[1], late)
                            rz = _limit_reflect(rz, mn[2], mx[2], late)
                            R = mat4_mul(mat4_mul(mat4_rot_x(rx), mat4_rot_y(ry)), mat4_rot_z(rz))
                    else:
                        rx = math.asin(max(-1.0, min(1.0, -R[9])))
                        if abs(rx) > _LIM88:
                            rx = -_LIM88 if rx < 0.0 else _LIM88
                        c = math.cos(rx)
                        ry = math.atan2(R[8] / c, R[10] / c)
                        rz = math.atan2(R[1] / c, R[5] / c)
                        rx = _limit_reflect(rx, mn[0], mx[0], late)
                        ry = _limit_reflect(ry, mn[1], mx[1], late)
                        rz = _limit_reflect(rz, mn[2], mx[2], late)
                        R = mat4_mul(mat4_mul(mat4_rot_z(rz), mat4_rot_x(rx)), mat4_rot_y(ry))
                    L.ikq = quat_from_mat4(R)

                L.local = mat4_local_trs(L.rest, R, L.t)
                for j in range(k, -1, -1):
                    self._build_world(bones[e.links[j]])
                self._build_world(T)
            if stop:
                break

    def _update_stage(self, after_physics: bool) -> None:
        bones = self.bones
        for b in bones:
            b.t = b.anim_t
            b.q = b.anim_q

        for layer in range(self.max_layer + 1):
            pass_a, pass_b, pass_c, pass_d, pass_e = self._stage_layers[(after_physics, layer)]
            # Pass A: IK-dependent append bones before IK
            for i in pass_a:
                self._build_local(bones[i], False)
            # Pass B: normal bones; IK links reset ikq
            for i in pass_b:
                b = bones[i]
                if b.type == BT_IK_LINK:
                    b.ikq = QUAT_IDENTITY
                    b.ik_done = False
                self._build_local(b, True)
            # Pass C: world matrices in bone index order
            for i in pass_c:
                self._build_world(bones[i])
            # Pass D: IK in IK-entry order
            for k in pass_d:
                e = self.iks[k]
                if e.enabled:
                    self._solve_ik(e)
            # Pass E: recompute post-IK append bones
            for i in pass_e:
                b = bones[i]
                self._build_local(b, True)
                self._build_world(b)

    def evaluate(self, frame: float) -> None:
        """Evaluate all bones at the given frame (static MMD FK/IK/append)."""
        self._animate(frame)
        self._update_stage(False)
        self._update_stage(True)

    def bone_world_position(self, idx: int) -> Vec3:
        """Posed world position of bone `idx` in MMD coordinates."""
        b = self.bones[idx]
        return transform_point(b.rest, b.out)

    def bone_skin_matrix(self, idx: int) -> Mat4:
        """MMD skinning matrix (`out`: bind pose -> posed, D3D row-major)."""
        return self.bones[idx].out
