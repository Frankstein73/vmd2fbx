"""Standalone Binary FBX 7.4 writer for Mixamo humanoid skeletal animations.

Produces a standard, self-contained FBX 7.4 binary file containing:
  - Complete Mixamo T-Pose LimbNode skeleton hierarchy (cm, RH Y-up +Z front)
  - BindPose matching the T-Pose skeleton
  - AnimationStack / AnimationLayer / AnimationCurveNode / AnimationCurve
    with per-frame XYZ Euler rotation curves (degrees) and Hips translation (cm)

Compatible with Blender, Unity (Humanoid), Unreal Engine, and Maya without any
external SDK or DCC dependencies.
"""
from __future__ import annotations

import array
import io
import struct
import zlib
from pathlib import Path
from typing import BinaryIO, List, Sequence, Tuple, Union

from .mixamo import MIXAMO_BONES, local_rest_translation
from .retarget import BakedMixamoAnimation

_FBX_VERSION = 7400
_HEAD_MAGIC = b"Kaydara FBX Binary  \x00\x1a\x00"
_NULL_SENTINEL = b"\x00" * 13
_FOOT_ID = bytes.fromhex("fa bc ab 09 d0 c8 d4 66 b1 76 fb 83 1c f7 26 7e")
_FOOT_MAGIC = bytes.fromhex("f8 5a 8c 6a de f5 d9 7e ec e9 0c e3 75 8f 29 0b")
_FILE_ID = bytes.fromhex("28 b3 2a eb b6 24 cc c2 bf c8 b0 2a a9 2b fc f1")

# FBX KTime ticks per second (46,186,158,000)
KTIME_ONE_SECOND = 46186158000

# FBX GlobalSettings TimeMode enum values
_TIME_MODE_BY_FPS = {
    24: 11,   # eFrames24
    25: 10,   # ePAL
    30: 6,    # eFrames30
    48: 12,   # eFrames48
    50: 13,   # eFrames50
    60: 14,   # eFrames60
    100: 15,  # eFrames100
    120: 16,  # eFrames120
}

# Containers that always emit a trailing null sentinel even when empty
_ALWAYS_NESTED = frozenset({
    b"References",
    b"Properties70",
    b"Objects",
    b"Connections",
    b"Takes",
})


class _FbxNode:
    """Low-level Binary FBX 7.4 node."""

    __slots__ = ("name", "props", "children", "_end_offset", "_props_len")

    def __init__(self, name: str) -> None:
        self.name: bytes = name.encode("ascii")
        self.props: List[Tuple[int, bytes]] = []
        self.children: List[_FbxNode] = []
        self._end_offset: int = 0
        self._props_len: int = 0

    def child(self, name: str) -> "_FbxNode":
        c = _FbxNode(name)
        self.children.append(c)
        return c

    def add_bool(self, v: bool) -> "_FbxNode":
        self.props.append((ord("C"), b"\x01" if v else b"\x00"))
        return self

    def add_int16(self, v: int) -> "_FbxNode":
        self.props.append((ord("Y"), struct.pack("<h", int(v))))
        return self

    def add_int32(self, v: int) -> "_FbxNode":
        self.props.append((ord("I"), struct.pack("<i", int(v))))
        return self

    def add_int64(self, v: int) -> "_FbxNode":
        self.props.append((ord("L"), struct.pack("<q", int(v))))
        return self

    def add_float32(self, v: float) -> "_FbxNode":
        self.props.append((ord("F"), struct.pack("<f", float(v))))
        return self

    def add_float64(self, v: float) -> "_FbxNode":
        self.props.append((ord("D"), struct.pack("<d", float(v))))
        return self

    def add_str(self, s: Union[str, bytes]) -> "_FbxNode":
        raw = s.encode("utf-8") if isinstance(s, str) else s
        self.props.append((ord("S"), struct.pack("<I", len(raw)) + raw))
        return self

    def add_raw(self, raw: bytes) -> "_FbxNode":
        self.props.append((ord("R"), struct.pack("<I", len(raw)) + raw))
        return self

    def _add_array(self, type_code: str, fmt: str, values: Sequence[Union[int, float]]) -> "_FbxNode":
        arr = array.array(fmt, values)
        if struct.pack("<H", 1) != array.array("H", [1]).tobytes():
            arr.byteswap()
        raw = arr.tobytes()
        if len(raw) > 128:
            comp = zlib.compress(raw, 1)
            if len(comp) < len(raw):
                payload = struct.pack("<III", len(arr), 1, len(comp)) + comp
                self.props.append((ord(type_code), payload))
                return self
        payload = struct.pack("<III", len(arr), 0, len(raw)) + raw
        self.props.append((ord(type_code), payload))
        return self

    def add_int32_array(self, values: Sequence[int]) -> "_FbxNode":
        return self._add_array("i", "i", values)

    def add_int64_array(self, values: Sequence[int]) -> "_FbxNode":
        return self._add_array("l", "q", values)

    def add_float32_array(self, values: Sequence[float]) -> "_FbxNode":
        return self._add_array("f", "f", values)

    def add_float64_array(self, values: Sequence[float]) -> "_FbxNode":
        return self._add_array("d", "d", values)

    def _needs_sentinel(self, is_last: bool) -> bool:
        if self.children:
            return True
        if (not self.props and not is_last) or self.name in _ALWAYS_NESTED:
            return True
        return False

    def calc_offsets(self, offset: int, is_last: bool) -> int:
        # 12 bytes (EndOffset, NumProperties, PropertyListLen) + 1 byte NameLen + Name
        offset += 13 + len(self.name)
        plen = 0
        for _, payload in self.props:
            plen += 1 + len(payload)
        self._props_len = plen
        offset += plen
        if self.children:
            last_child = self.children[-1]
            for c in self.children:
                offset = c.calc_offsets(offset, c is last_child)
            offset += 13
        elif self._needs_sentinel(is_last):
            offset += 13
        self._end_offset = offset
        return offset

    def write(self, out: BinaryIO, is_last: bool) -> None:
        out.write(struct.pack("<III", self._end_offset, len(self.props), self._props_len))
        out.write(bytes((len(self.name),)))
        out.write(self.name)
        for tcode, payload in self.props:
            out.write(bytes((tcode,)))
            out.write(payload)
        if self.children:
            last_child = self.children[-1]
            for c in self.children:
                c.write(out, c is last_child)
            out.write(_NULL_SENTINEL)
        elif self._needs_sentinel(is_last):
            out.write(_NULL_SENTINEL)


def _p70_add(p70: _FbxNode, name: str, typ: str, subtype: str, flags: str, *vals: object) -> _FbxNode:
    n = p70.child("P")
    n.add_str(name).add_str(typ).add_str(subtype).add_str(flags)
    for v in vals:
        if isinstance(v, bool):
            n.add_int32(1 if v else 0)
        elif isinstance(v, int):
            if typ in ("KTime", "ULongLong", "LongLong"):
                n.add_int64(v)
            else:
                n.add_int32(v)
        elif isinstance(v, float):
            n.add_float64(v)
        elif isinstance(v, str):
            n.add_str(v)
        else:
            raise TypeError(f"Unsupported P70 value type: {type(v)}")
    return n


def _fbx_name(name: str, cls: str) -> bytes:
    """FBX 7.4 object name convention: '<name>\\x00\\x01<Class>'."""
    return name.encode("utf-8") + b"\x00\x01" + cls.encode("ascii")


def _ktime_for_frame(frame: int, fps: float) -> int:
    return int(round(frame * (KTIME_ONE_SECOND / fps)))


def build_fbx_bytes(anim: BakedMixamoAnimation, take_name: str = "mixamo.com") -> bytes:
    """Serialize a BakedMixamoAnimation into Binary FBX 7.4 bytes."""
    fps = anim.fps
    start_kt = _ktime_for_frame(anim.start_frame, fps)
    stop_kt = _ktime_for_frame(anim.end_frame, fps)
    num_frames = anim.end_frame - anim.start_frame + 1
    key_times = [_ktime_for_frame(anim.start_frame + i, fps) for i in range(num_frames)]

    fps_int = int(round(fps))
    time_mode = _TIME_MODE_BY_FPS.get(fps_int, 17)  # 17 = eCustom

    # Deterministic unique int64 object IDs
    next_id = [1000000]

    def alloc_id() -> int:
        oid = next_id[0]
        next_id[0] += 1
        return oid

    root_nodes: List[_FbxNode] = []

    # 1. FBXHeaderExtension
    hdr = _FbxNode("FBXHeaderExtension")
    hdr.child("FBXHeaderVersion").add_int32(1003)
    hdr.child("FBXVersion").add_int32(_FBX_VERSION)
    hdr.child("EncryptionType").add_int32(0)
    ts = hdr.child("CreationTimeStamp")
    ts.child("Version").add_int32(1000)
    ts.child("Year").add_int32(2026)
    ts.child("Month").add_int32(1)
    ts.child("Day").add_int32(1)
    ts.child("Hour").add_int32(0)
    ts.child("Minute").add_int32(0)
    ts.child("Second").add_int32(0)
    ts.child("Millisecond").add_int32(0)
    hdr.child("Creator").add_str("vmd2fbx 0.1.0")
    root_nodes.append(hdr)

    # FileId / CreationTime / Creator
    n_fid = _FbxNode("FileId")
    n_fid.add_raw(_FILE_ID)
    root_nodes.append(n_fid)

    n_ct = _FbxNode("CreationTime")
    n_ct.add_str("1970-01-01 10:00:00:000")
    root_nodes.append(n_ct)

    n_cr = _FbxNode("Creator")
    n_cr.add_str("vmd2fbx 0.1.0")
    root_nodes.append(n_cr)

    # 2. GlobalSettings
    gs = _FbxNode("GlobalSettings")
    gs.child("Version").add_int32(1000)
    gs_p = gs.child("Properties70")
    _p70_add(gs_p, "UpAxis", "int", "Integer", "", 1)
    _p70_add(gs_p, "UpAxisSign", "int", "Integer", "", 1)
    _p70_add(gs_p, "FrontAxis", "int", "Integer", "", 2)
    _p70_add(gs_p, "FrontAxisSign", "int", "Integer", "", 1)
    _p70_add(gs_p, "CoordAxis", "int", "Integer", "", 0)
    _p70_add(gs_p, "CoordAxisSign", "int", "Integer", "", 1)
    _p70_add(gs_p, "OriginalUpAxis", "int", "Integer", "", 1)
    _p70_add(gs_p, "OriginalUpAxisSign", "int", "Integer", "", 1)
    _p70_add(gs_p, "UnitScaleFactor", "double", "Number", "", 1.0)
    _p70_add(gs_p, "OriginalUnitScaleFactor", "double", "Number", "", 1.0)
    _p70_add(gs_p, "TimeSpanStart", "KTime", "Time", "", start_kt)
    _p70_add(gs_p, "TimeSpanStop", "KTime", "Time", "", stop_kt)
    _p70_add(gs_p, "TimeMode", "enum", "", "", time_mode)
    _p70_add(gs_p, "CustomFrameRate", "double", "Number", "", float(fps))
    root_nodes.append(gs)

    # 3. Documents & References
    docs = _FbxNode("Documents")
    docs.child("Count").add_int32(1)
    doc = docs.child("Document")
    doc.add_int64(alloc_id()).add_str("").add_str("Scene")
    doc_p = doc.child("Properties70")
    _p70_add(doc_p, "SourceObject", "object", "", "")
    _p70_add(doc_p, "ActiveAnimStackName", "KString", "", "", take_name)
    doc.child("RootNode").add_int64(0)
    root_nodes.append(docs)

    refs = _FbxNode("References")
    root_nodes.append(refs)

    # Prepare Objects & Connections first so Definitions has exact counts
    objects = _FbxNode("Objects")
    connections = _FbxNode("Connections")

    def connect_oo(src_id: int, dst_id: int) -> None:
        connections.child("C").add_str("OO").add_int64(src_id).add_int64(dst_id)

    def connect_op(src_id: int, dst_id: int, prop_name: str) -> None:
        connections.child("C").add_str("OP").add_int64(src_id).add_int64(dst_id).add_str(prop_name)

    # Build skeleton LimbNodes + NodeAttributes
    bone_model_id: dict[str, int] = {}
    num_models = 0
    num_attrs = 0

    for mb in MIXAMO_BONES:
        attr_id = alloc_id()
        model_id = alloc_id()
        bone_model_id[mb.name] = model_id
        num_models += 1
        num_attrs += 1

        na = objects.child("NodeAttribute")
        na.add_int64(attr_id).add_str(_fbx_name(mb.name, "NodeAttribute")).add_str("LimbNode")
        na_p = na.child("Properties70")
        _p70_add(na_p, "Size", "double", "Number", "", 1.0)
        na.child("TypeFlags").add_str("Skeleton")

        loc = local_rest_translation(mb)
        md = objects.child("Model")
        md.add_int64(model_id).add_str(_fbx_name(mb.name, "Model")).add_str("LimbNode")
        md.child("Version").add_int32(232)
        mp = md.child("Properties70")
        _p70_add(mp, "RotationActive", "bool", "", "", 1)
        _p70_add(mp, "InheritType", "enum", "", "", 1)
        _p70_add(mp, "ScalingMax", "Vector3D", "Vector", "", 0.0, 0.0, 0.0)
        _p70_add(mp, "DefaultAttributeIndex", "int", "Integer", "", 0)
        _p70_add(mp, "Lcl Translation", "Lcl Translation", "", "A", loc[0], loc[1], loc[2])
        _p70_add(mp, "Lcl Rotation", "Lcl Rotation", "", "A", 0.0, 0.0, 0.0)
        _p70_add(mp, "Lcl Scaling", "Lcl Scaling", "", "A", 1.0, 1.0, 1.0)
        md.child("Shading").add_bool(True)
        md.child("Culling").add_str("CullingOff")

        parent_id = bone_model_id[mb.parent] if mb.parent else 0
        connect_oo(model_id, parent_id)
        connect_oo(attr_id, model_id)

    # BindPose
    pose_id = alloc_id()
    pose = objects.child("Pose")
    pose.add_int64(pose_id).add_str(_fbx_name("BindPose", "Pose")).add_str("BindPose")
    pose.child("Type").add_str("BindPose")
    pose.child("Version").add_int32(100)
    pose.child("NbPoseNodes").add_int32(len(MIXAMO_BONES))
    for mb in MIXAMO_BONES:
        wx, wy, wz = mb.rest_world
        pn = pose.child("PoseNode")
        pn.child("Node").add_int64(bone_model_id[mb.name])
        pn.child("Matrix").add_float64_array((
            1.0, 0.0, 0.0, 0.0,
            0.0, 1.0, 0.0, 0.0,
            0.0, 0.0, 1.0, 0.0,
            wx,  wy,  wz,  1.0,
        ))

    # AnimationStack + AnimationLayer
    stack_id = alloc_id()
    layer_id = alloc_id()

    astack = objects.child("AnimationStack")
    astack.add_int64(stack_id).add_str(_fbx_name(take_name, "AnimStack")).add_str("")
    sp = astack.child("Properties70")
    _p70_add(sp, "LocalStart", "KTime", "Time", "", start_kt)
    _p70_add(sp, "LocalStop", "KTime", "Time", "", stop_kt)
    _p70_add(sp, "ReferenceStart", "KTime", "Time", "", start_kt)
    _p70_add(sp, "ReferenceStop", "KTime", "Time", "", stop_kt)

    alayer = objects.child("AnimationLayer")
    alayer.add_int64(layer_id).add_str(_fbx_name("BaseLayer", "AnimLayer")).add_str("")
    connect_oo(layer_id, stack_id)

    num_curve_nodes = 0
    num_curves = 0

    def add_vec3_curve(model_id: int, node_label: str, prop_name: str, series: Sequence[Tuple[float, float, float]]) -> None:
        nonlocal num_curve_nodes, num_curves
        cn_id = alloc_id()
        num_curve_nodes += 1
        d0 = series[0] if series else (0.0, 0.0, 0.0)
        cn = objects.child("AnimationCurveNode")
        cn.add_int64(cn_id).add_str(_fbx_name(node_label, "AnimCurveNode")).add_str("")
        cp = cn.child("Properties70")
        _p70_add(cp, "d|X", "Number", "", "A", float(d0[0]))
        _p70_add(cp, "d|Y", "Number", "", "A", float(d0[1]))
        _p70_add(cp, "d|Z", "Number", "", "A", float(d0[2]))
        connect_oo(cn_id, layer_id)
        connect_op(cn_id, model_id, prop_name)

        for axis_i, axis_prop in enumerate(("d|X", "d|Y", "d|Z")):
            c_id = alloc_id()
            num_curves += 1
            vals = [float(v[axis_i]) for v in series]
            ac = objects.child("AnimationCurve")
            ac.add_int64(c_id).add_str(_fbx_name("", "AnimCurve")).add_str("")
            ac.child("Default").add_float64(vals[0] if vals else 0.0)
            ac.child("KeyVer").add_int32(4008)
            ac.child("KeyTime").add_int64_array(key_times)
            ac.child("KeyValueFloat").add_float32_array(vals)
            # Linear interpolation flag (2 = eInterpolationLinear)
            ac.child("KeyAttrFlags").add_int32_array([2])
            ac.child("KeyAttrDataFloat").add_float32_array([0.0, 0.0, 0.0, 0.0])
            ac.child("KeyAttrRefCount").add_int32_array([num_frames])
            connect_op(c_id, cn_id, axis_prop)

    # Hips translation curve
    add_vec3_curve(bone_model_id["mixamorig:Hips"], "T", "Lcl Translation", anim.hips_translations)

    # Per-bone rotation curves (XYZ degrees)
    for mb in MIXAMO_BONES:
        rot_series = anim.bone_rotations_deg.get(mb.name)
        if rot_series is not None:
            add_vec3_curve(bone_model_id[mb.name], "R", "Lcl Rotation", rot_series)

    # 4. Definitions
    defs = _FbxNode("Definitions")
    defs.child("Version").add_int32(100)
    total_count = 1 + num_models + num_attrs + 1 + 1 + 1 + num_curve_nodes + num_curves
    defs.child("Count").add_int32(total_count)

    def add_ot(typ: str, count: int) -> _FbxNode:
        ot = defs.child("ObjectType")
        ot.add_str(typ)
        ot.child("Count").add_int32(count)
        return ot

    add_ot("GlobalSettings", 1)

    ot_model = add_ot("Model", num_models)
    pt = ot_model.child("PropertyTemplate").add_str("FbxNode")
    pt_p = pt.child("Properties70")
    _p70_add(pt_p, "QuaternionInterpolate", "enum", "", "", 0)
    _p70_add(pt_p, "RotationOffset", "Vector3D", "Vector", "", 0.0, 0.0, 0.0)
    _p70_add(pt_p, "RotationPivot", "Vector3D", "Vector", "", 0.0, 0.0, 0.0)
    _p70_add(pt_p, "ScalingOffset", "Vector3D", "Vector", "", 0.0, 0.0, 0.0)
    _p70_add(pt_p, "ScalingPivot", "Vector3D", "Vector", "", 0.0, 0.0, 0.0)
    _p70_add(pt_p, "TranslationActive", "bool", "", "", 0)
    _p70_add(pt_p, "RotationActive", "bool", "", "", 0)
    _p70_add(pt_p, "RotationOrder", "enum", "", "", 0)  # 0 = eOrderXYZ
    _p70_add(pt_p, "PreRotation", "Vector3D", "Vector", "", 0.0, 0.0, 0.0)
    _p70_add(pt_p, "PostRotation", "Vector3D", "Vector", "", 0.0, 0.0, 0.0)
    _p70_add(pt_p, "InheritType", "enum", "", "", 0)
    _p70_add(pt_p, "Lcl Translation", "Lcl Translation", "", "A", 0.0, 0.0, 0.0)
    _p70_add(pt_p, "Lcl Rotation", "Lcl Rotation", "", "A", 0.0, 0.0, 0.0)
    _p70_add(pt_p, "Lcl Scaling", "Lcl Scaling", "", "A", 1.0, 1.0, 1.0)
    _p70_add(pt_p, "Visibility", "Visibility", "", "A", 1.0)

    add_ot("NodeAttribute", num_attrs)
    add_ot("Pose", 1)
    add_ot("AnimationStack", 1)
    add_ot("AnimationLayer", 1)
    add_ot("AnimationCurveNode", num_curve_nodes)
    add_ot("AnimationCurve", num_curves)

    root_nodes.append(defs)
    root_nodes.append(objects)
    root_nodes.append(connections)

    # 5. Takes
    takes = _FbxNode("Takes")
    takes.child("Current").add_str(take_name)
    tk = takes.child("Take")
    tk.add_str(take_name)
    tk.child("FileName").add_str(f"{take_name}.tak")
    tk.child("LocalTime").add_int64(start_kt).add_int64(stop_kt)
    tk.child("ReferenceTime").add_int64(start_kt).add_int64(stop_kt)
    root_nodes.append(takes)

    # Compute exact offsets and serialize
    buf = io.BytesIO()
    buf.write(_HEAD_MAGIC)
    buf.write(struct.pack("<I", _FBX_VERSION))

    ofs = buf.tell()
    last_root = root_nodes[-1]
    for node in root_nodes:
        ofs = node.calc_offsets(ofs, node is last_root)
    for node in root_nodes:
        node.write(buf, node is last_root)
    buf.write(_NULL_SENTINEL)

    # FBX 7.4 Binary Footer
    buf.write(_FOOT_ID)
    buf.write(b"\x00" * 4)
    cur = buf.tell()
    pad = ((cur + 15) & ~15) - cur
    if pad == 0:
        pad = 16
    buf.write(b"\x00" * pad)
    buf.write(struct.pack("<I", _FBX_VERSION))
    buf.write(b"\x00" * 120)
    buf.write(_FOOT_MAGIC)

    return buf.getvalue()


def write_fbx(path: Union[str, Path], anim: BakedMixamoAnimation, take_name: str = "mixamo.com") -> Path:
    """Write a BakedMixamoAnimation to a Binary FBX 7.4 file."""
    out_path = Path(path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_bytes(build_fbx_bytes(anim, take_name=take_name))
    return out_path
