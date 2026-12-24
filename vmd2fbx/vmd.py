"""Binary Vocaloid Motion Data (.vmd) parser.

Supports both VMD version 2 ("Vocaloid Motion Data 0002", 20-byte model name)
and legacy VMD version 1 ("Vocaloid Motion Data file", 10-byte model name).
Extracts bone keyframes (with MMD's 16-byte Bezier interpolation parameters)
and IK on/off toggle keyframes from the Show/IK property section.
"""
from __future__ import annotations

import struct
from dataclasses import dataclass, field
from pathlib import Path
from typing import Dict, List, Tuple, Union


def _decode_cp932(raw: bytes) -> str:
    """Decode a null-terminated Shift-JIS (cp932) string the way MMD does."""
    nul = raw.find(b"\x00")
    if nul != -1:
        raw = raw[:nul]
    return raw.decode("cp932", errors="replace")


@dataclass(frozen=True)
class VmdBoneKey:
    frame: int
    pos: Tuple[float, float, float]
    rot: Tuple[float, float, float, float]  # (x, y, z, w)
    # 16 signed int8 values: x1[X,Y,Z,R], y1[X,Y,Z,R], x2[X,Y,Z,R], y2[X,Y,Z,R]
    ip: Tuple[int, ...]


@dataclass
class VmdMotion:
    model_name: str
    bone_tracks: Dict[str, List[VmdBoneKey]] = field(default_factory=dict)
    ik_tracks: Dict[str, List[Tuple[int, bool]]] = field(default_factory=dict)
    max_frame: int = 0
    visibility: Dict[int, bool] = field(default_factory=dict)


def _extract_ip16(raw64: bytes) -> Tuple[int, ...]:
    """Extract MMD's 16 interpolation control bytes from the 64-byte VMD block.

    In VMD, the 64-byte block stores 4x4x4 bytes where the first 16 bytes are:
      [0..3]   = x1 for X, Y, Z, R
      [4..7]   = y1 for X, Y, Z, R
      [8..11]  = x2 for X, Y, Z, R
      [12..15] = y2 for X, Y, Z, R
    (MMD reads them as signed int8.)
    """
    return struct.unpack_from("<16b", raw64, 0)


def load_vmd_bytes(data: bytes) -> VmdMotion:
    """Parse raw VMD bytes into a VmdMotion."""
    if len(data) < 40:
        raise ValueError("File is too short to be a valid VMD file")

    magic = data[:30]
    if magic.startswith(b"Vocaloid Motion Data 0002"):
        name_len = 20
    elif magic.startswith(b"Vocaloid Motion Data file"):
        name_len = 10
    else:
        raise ValueError(f"Unrecognized VMD header: {magic[:25]!r}")

    pos = 30
    model_name = _decode_cp932(data[pos : pos + name_len])
    pos += name_len

    motion = VmdMotion(model_name=model_name)
    max_frame = 0

    # 1. Bone keyframes (111 bytes each: 15s + I + 7f + 64s)
    if pos + 4 > len(data):
        return motion
    (bone_count,) = struct.unpack_from("<I", data, pos)
    pos += 4

    bone_struct = struct.Struct("<15sI7f64s")
    if pos + bone_count * bone_struct.size > len(data):
        raise ValueError(
            f"Truncated VMD bone section: expected {bone_count} keys "
            f"({bone_count * bone_struct.size} bytes), got {len(data) - pos} bytes"
        )

    # Deduplicate same-frame keys by keeping the latest entry (matches MMD load order)
    raw_bones: Dict[str, Dict[int, VmdBoneKey]] = {}
    for _ in range(bone_count):
        name_b, frame, px, py, pz, qx, qy, qz, qw, ip64 = bone_struct.unpack_from(data, pos)
        pos += bone_struct.size
        name = _decode_cp932(name_b)
        if frame > max_frame:
            max_frame = frame
        # Guard against zero quaternion in malformed VMDs
        if qx == 0.0 and qy == 0.0 and qz == 0.0 and qw == 0.0:
            qw = 1.0
        key = VmdBoneKey(
            frame=frame,
            pos=(px, py, pz),
            rot=(qx, qy, qz, qw),
            ip=_extract_ip16(ip64),
        )
        bucket = raw_bones.get(name)
        if bucket is None:
            raw_bones[name] = {frame: key}
        else:
            bucket[frame] = key

    for name, bucket in raw_bones.items():
        motion.bone_tracks[name] = [bucket[f] for f in sorted(bucket)]

    # 2. Morph keyframes (23 bytes each: 15s + I + f) — skip past them
    if pos + 4 <= len(data):
        (morph_count,) = struct.unpack_from("<I", data, pos)
        pos += 4
        pos += morph_count * 23

    # 3. Camera keyframes (61 bytes each) — skip
    if pos + 4 <= len(data):
        (cam_count,) = struct.unpack_from("<I", data, pos)
        pos += 4
        pos += cam_count * 61

    # 4. Light keyframes (28 bytes each) — skip
    if pos + 4 <= len(data):
        (light_count,) = struct.unpack_from("<I", data, pos)
        pos += 4
        pos += light_count * 28

    # 5. Self-shadow keyframes (9 bytes each) — skip
    if pos + 4 <= len(data):
        (shadow_count,) = struct.unpack_from("<I", data, pos)
        pos += 4
        pos += shadow_count * 9

    # 6. Show / IK toggle keyframes
    if pos + 4 <= len(data):
        (prop_count,) = struct.unpack_from("<I", data, pos)
        pos += 4
        raw_ik: Dict[str, Dict[int, bool]] = {}
        for _ in range(prop_count):
            if pos + 9 > len(data):
                raise ValueError('Truncated Show/IK key')
            frame, visible, ik_count = struct.unpack_from("<IBI", data, pos)
            motion.visibility[frame] = bool(visible)
            pos += 9
            if frame > max_frame:
                max_frame = frame
            for _ in range(ik_count):
                if pos + 21 > len(data):
                    raise ValueError('Truncated IK switch')
                ik_name_b, enabled_b = struct.unpack_from("<20sB", data, pos)
                pos += 21
                ik_name = _decode_cp932(ik_name_b)
                bucket_ik = raw_ik.get(ik_name)
                if bucket_ik is None:
                    raw_ik[ik_name] = {frame: bool(enabled_b)}
                else:
                    bucket_ik[frame] = bool(enabled_b)

        for ik_name, bucket_ik in raw_ik.items():
            motion.ik_tracks[ik_name] = [(f, bucket_ik[f]) for f in sorted(bucket_ik)]

    motion.max_frame = max_frame
    return motion


def load_vmd(path: Union[str, Path]) -> VmdMotion:
    """Load and parse a .vmd file from disk."""
    return load_vmd_bytes(Path(path).read_bytes())
