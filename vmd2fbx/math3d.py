"""3D math utilities: D3DX row-vector conventions (for MMD 9.32 solver) and
right-handed column-vector 3x3 rotations / FBX Euler XYZ utilities.

D3DX conventions (left-handed Y-up, row-vector multiplication v' = v * M):
  - Vec3: (x, y, z)
  - Quat: (x, y, z, w)
  - Mat4: flat 16-float tuple in row-major order (m[row*4 + col])
  - Quaternion multiplication q_mul(a, b) applies `a` first, then `b` (Hamilton b * a).
"""
from __future__ import annotations

import math
from typing import Optional, Tuple

Vec3 = Tuple[float, float, float]
Quat = Tuple[float, float, float, float]  # (x, y, z, w)
Mat4 = Tuple[float, ...]                  # 16 floats, row-major
Mat3 = Tuple[float, ...]                  # 9 floats, row-major (column-vector convention)

QUAT_IDENTITY: Quat = (0.0, 0.0, 0.0, 1.0)
MAT4_IDENTITY: Mat4 = (
    1.0, 0.0, 0.0, 0.0,
    0.0, 1.0, 0.0, 0.0,
    0.0, 0.0, 1.0, 0.0,
    0.0, 0.0, 0.0, 1.0,
)
MAT3_IDENTITY: Mat3 = (
    1.0, 0.0, 0.0,
    0.0, 1.0, 0.0,
    0.0, 0.0, 1.0,
)

# MMD 9.32 constants
_MMD_PI314 = 3.14
_MMD_EPS = 1.1920928955078125e-07
_MMD_BEZIER_K = 0.023622000589966774


# ---------------------------------------------------------------------------
# D3DX / MMD row-vector math
# ---------------------------------------------------------------------------

def vec3_normalize(v: Vec3) -> Vec3:
    x, y, z = v
    l = math.sqrt(x * x + y * y + z * z)
    if l > 0.0:
        inv = 1.0 / l
        return (x * inv, y * inv, z * inv)
    return (0.0, 0.0, 0.0)


def quat_normalize(q: Quat) -> Quat:
    x, y, z, w = q
    l = math.sqrt(x * x + y * y + z * z + w * w)
    if l > 0.0:
        inv = 1.0 / l
        return (x * inv, y * inv, z * inv, w * inv)
    return QUAT_IDENTITY


def quat_mul(a: Quat, b: Quat) -> Quat:
    """D3DXQuaternionMultiply(a, b): applies rotation `a` first, then `b` (= Hamilton b * a)."""
    ax, ay, az, aw = a
    bx, by, bz, bw = b
    return (
        bw * ax + bx * aw + by * az - bz * ay,
        bw * ay - bx * az + by * aw + bz * ax,
        bw * az + bx * ay - by * ax + bz * aw,
        bw * aw - bx * ax - by * ay - bz * az,
    )


def quat_power_mmd(q: Quat, ratio: float) -> Quat:
    """q^ratio matching MMD 9.32 (including the 3.14f half-angle wrap quirk)."""
    qx, qy, qz, qw = q
    if qw > 1.0:
        qw = 1.0
    elif qw < -1.0:
        qw = -1.0
    half = math.acos(qw)
    if qw < 0.0:
        half -= _MMD_PI314
    n = math.sqrt(qx * qx + qy * qy + qz * qz)
    if half == 0.0 or n < _MMD_EPS:
        return QUAT_IDENTITY
    half *= ratio
    s = math.sin(half) / n
    return (qx * s, qy * s, qz * s, math.cos(half))


def bezier_mmd(x1: int, y1: int, x2: int, y2: int, x: float) -> float:
    """MMD 9.32 keyframe cubic Bezier evaluation (12-step binary search)."""
    if x1 == y1 and x2 == y2:
        return x
    fx1 = float(x1) * _MMD_BEZIER_K
    fx2 = float(x2) * _MMD_BEZIER_K
    t = 0.5
    step = 0.5
    for _ in range(12):
        step *= 0.5
        s = 1.0 - t
        a = (s * s * t) * fx1 + (s * t * t) * fx2 + t * t * t
        if x == a:
            break
        if x > a:
            t += step
        else:
            t -= step
    s = 1.0 - t
    return (s * s * t) * (float(y1) * _MMD_BEZIER_K) + (s * t * t) * (float(y2) * _MMD_BEZIER_K) + t * t * t


def slerp_mmd(a: Quat, b: Quat, t: float) -> Quat:
    """MMD 9.32 keyframe quaternion slerp."""
    ax, ay, az, aw = a
    bx, by, bz, bw = b
    d = by * ay + ax * bx + bz * az + bw * aw
    if 1.0 - d * d <= 0.0:
        return a
    dc = d
    if d > 1.0:
        dc = 0.99999899
    elif d < -1.0:
        dc = -0.99999899
    th = math.acos(dc)
    if dc >= 0.0 or th <= 1.5707960:
        s = math.sin(th)
        if s == 0.0:
            return a
        inv_s = 1.0 / s
        wa = math.sin((1.0 - t) * th) * inv_s
        wb = math.sin(th * t) * inv_s
        return (ax * wa + wb * bx, wa * ay + wb * by, wb * bz + wa * az, wb * bw + wa * aw)
    else:
        th2 = math.acos(-dc)
        s = math.sin(th2)
        if s == 0.0:
            return a
        inv_s = 1.0 / s
        wa = math.sin((1.0 - t) * th2) * inv_s
        wb = math.sin(th2 * t) * inv_s
        return (ax * wa - wb * bx, wa * ay - wb * by, wa * az - wb * bz, wa * aw - wb * bw)


def mat4_mul(a: Mat4, b: Mat4) -> Mat4:
    """Row-major 4x4 matrix multiplication a * b."""
    a0, a1, a2, a3, a4, a5, a6, a7, a8, a9, a10, a11, a12, a13, a14, a15 = a
    b0, b1, b2, b3, b4, b5, b6, b7, b8, b9, b10, b11, b12, b13, b14, b15 = b
    return (
        a0 * b0 + a1 * b4 + a2 * b8 + a3 * b12,
        a0 * b1 + a1 * b5 + a2 * b9 + a3 * b13,
        a0 * b2 + a1 * b6 + a2 * b10 + a3 * b14,
        a0 * b3 + a1 * b7 + a2 * b11 + a3 * b15,

        a4 * b0 + a5 * b4 + a6 * b8 + a7 * b12,
        a4 * b1 + a5 * b5 + a6 * b9 + a7 * b13,
        a4 * b2 + a5 * b6 + a6 * b10 + a7 * b14,
        a4 * b3 + a5 * b7 + a6 * b11 + a7 * b15,

        a8 * b0 + a9 * b4 + a10 * b8 + a11 * b12,
        a8 * b1 + a9 * b5 + a10 * b9 + a11 * b13,
        a8 * b2 + a9 * b6 + a10 * b10 + a11 * b14,
        a8 * b3 + a9 * b7 + a10 * b11 + a11 * b15,

        a12 * b0 + a13 * b4 + a14 * b8 + a15 * b12,
        a12 * b1 + a13 * b5 + a14 * b9 + a15 * b13,
        a12 * b2 + a13 * b6 + a14 * b10 + a15 * b14,
        a12 * b3 + a13 * b7 + a14 * b11 + a15 * b15,
    )


def mat4_from_quat(q: Quat) -> Mat4:
    """D3DXMatrixRotationQuaternion."""
    x, y, z, w = q
    xx, yy, zz = x * x, y * y, z * z
    xy, xz, yz = x * y, x * z, y * z
    xw, yw, zw = x * w, y * w, z * w
    return (
        1.0 - 2.0 * (yy + zz), 2.0 * (xy + zw),       2.0 * (xz - yw),       0.0,
        2.0 * (xy - zw),       1.0 - 2.0 * (xx + zz), 2.0 * (yz + xw),       0.0,
        2.0 * (xz + yw),       2.0 * (yz - xw),       1.0 - 2.0 * (xx + yy), 0.0,
        0.0,                   0.0,                   0.0,                   1.0,
    )


def mat4_rot_x(a: float) -> Mat4:
    """D3DXMatrixRotationX."""
    s, c = math.sin(a), math.cos(a)
    return (
        1.0, 0.0, 0.0, 0.0,
        0.0, c,   s,   0.0,
        0.0, -s,  c,   0.0,
        0.0, 0.0, 0.0, 1.0,
    )


def mat4_rot_y(a: float) -> Mat4:
    """D3DXMatrixRotationY."""
    s, c = math.sin(a), math.cos(a)
    return (
        c,   0.0, -s,  0.0,
        0.0, 1.0, 0.0, 0.0,
        s,   0.0, c,   0.0,
        0.0, 0.0, 0.0, 1.0,
    )


def mat4_rot_z(a: float) -> Mat4:
    """D3DXMatrixRotationZ."""
    s, c = math.sin(a), math.cos(a)
    return (
        c,   s,   0.0, 0.0,
        -s,  c,   0.0, 0.0,
        0.0, 0.0, 1.0, 0.0,
        0.0, 0.0, 0.0, 1.0,
    )


def mat4_local_trs(rest: Vec3, r: Mat4, t: Vec3) -> Mat4:
    """Compute T(-rest) * R * T(t) * T(rest) directly (fast exact match to D3DX chain)."""
    rx, ry, rz = rest
    tx, ty, tz = t
    r00, r01, r02 = r[0], r[1], r[2]
    r10, r11, r12 = r[4], r[5], r[6]
    r20, r21, r22 = r[8], r[9], r[10]
    m30 = -rx * r00 - ry * r10 - rz * r20 + tx + rx
    m31 = -rx * r01 - ry * r11 - rz * r21 + ty + ry
    m32 = -rx * r02 - ry * r12 - rz * r22 + tz + rz
    return (
        r00, r01, r02, 0.0,
        r10, r11, r12, 0.0,
        r20, r21, r22, 0.0,
        m30, m31, m32, 1.0,
    )


def quat_from_mat4(m: Mat4) -> Quat:
    """D3DXQuaternionRotationMatrix."""
    m00, m01, m02 = m[0], m[1], m[2]
    m10, m11, m12 = m[4], m[5], m[6]
    m20, m21, m22 = m[8], m[9], m[10]
    tr = m00 + m11 + m22
    if tr > 0.0:
        s = math.sqrt(tr + 1.0)
        qw = s * 0.5
        s = 0.5 / s
        return ((m12 - m21) * s, (m20 - m02) * s, (m01 - m10) * s, qw)
    if m00 >= m11 and m00 >= m22:
        s = math.sqrt(m00 - (m11 + m22) + 1.0)
        qx = s * 0.5
        s = 0.5 / s
        return (qx, (m01 + m10) * s, (m02 + m20) * s, (m12 - m21) * s)
    if m11 >= m22:
        s = math.sqrt(m11 - (m22 + m00) + 1.0)
        qy = s * 0.5
        s = 0.5 / s
        return ((m10 + m01) * s, qy, (m12 + m21) * s, (m20 - m02) * s)
    s = math.sqrt(m22 - (m00 + m11) + 1.0)
    qz = s * 0.5
    s = 0.5 / s
    return ((m20 + m02) * s, (m21 + m12) * s, qz, (m01 - m10) * s)


def transform_point(p: Vec3, m: Mat4) -> Vec3:
    """Row-vector point transform p * M."""
    x, y, z = p
    return (
        x * m[0] + y * m[4] + z * m[8] + m[12],
        x * m[1] + y * m[5] + z * m[9] + m[13],
        x * m[2] + y * m[6] + z * m[10] + m[14],
    )


# ---------------------------------------------------------------------------
# Right-handed column-vector 3x3 rotation math (for Mixamo / FBX)
# ---------------------------------------------------------------------------

def mmd_skin_rot_to_fbx_mat3(m: Mat4) -> Mat3:
    """Convert a D3DX left-handed row-vector skinning matrix's rotation part into a
    right-handed column-vector 3x3 rotation matrix via R_fbx = D * M^T * D,
    where D = diag(1, 1, -1) (negates Z so MMD -Z front becomes FBX +Z front).
    """
    # M^T has (i, j) = M[j, i]. Conjugating by diag(1, 1, -1) negates entries
    # where (i == 2) xor (j == 2).
    return (
         m[0],  m[4], -m[8],
         m[1],  m[5], -m[9],
        -m[2], -m[6],  m[10],
    )


def mat3_mul(a: Mat3, b: Mat3) -> Mat3:
    """Standard 3x3 matrix multiplication a * b."""
    a0, a1, a2, a3, a4, a5, a6, a7, a8 = a
    b0, b1, b2, b3, b4, b5, b6, b7, b8 = b
    return (
        a0 * b0 + a1 * b3 + a2 * b6,
        a0 * b1 + a1 * b4 + a2 * b7,
        a0 * b2 + a1 * b5 + a2 * b8,

        a3 * b0 + a4 * b3 + a5 * b6,
        a3 * b1 + a4 * b4 + a5 * b7,
        a3 * b2 + a4 * b5 + a5 * b8,

        a6 * b0 + a7 * b3 + a8 * b6,
        a6 * b1 + a7 * b4 + a8 * b7,
        a6 * b2 + a7 * b5 + a8 * b8,
    )


def mat3_transpose(a: Mat3) -> Mat3:
    return (
        a[0], a[3], a[6],
        a[1], a[4], a[7],
        a[2], a[5], a[8],
    )


def mat3_vec(m: Mat3, v: Vec3) -> Vec3:
    x, y, z = v
    return (
        m[0] * x + m[1] * y + m[2] * z,
        m[3] * x + m[4] * y + m[5] * z,
        m[6] * x + m[7] * y + m[8] * z,
    )


def mat3_rot_x_rh(rad: float) -> Mat3:
    c, s = math.cos(rad), math.sin(rad)
    return (
        1.0, 0.0, 0.0,
        0.0, c,  -s,
        0.0, s,   c,
    )


def mat3_rot_y_rh(rad: float) -> Mat3:
    c, s = math.cos(rad), math.sin(rad)
    return (
         c,  0.0, s,
        0.0, 1.0, 0.0,
        -s,  0.0, c,
    )


def mat3_rot_z_rh(rad: float) -> Mat3:
    c, s = math.cos(rad), math.sin(rad)
    return (
        c,  -s,  0.0,
        s,   c,  0.0,
        0.0, 0.0, 1.0,
    )


def mat3_from_euler_xyz_rh(rx: float, ry: float, rz: float) -> Mat3:
    """FBX eOrderXYZ rotation matrix: R = Rz(rz) * Ry(ry) * Rx(rx) (column-vector)."""
    cx, sx = math.cos(rx), math.sin(rx)
    cy, sy = math.cos(ry), math.sin(ry)
    cz, sz = math.cos(rz), math.sin(rz)
    return (
        cy * cz, cz * sx * sy - cx * sz, cx * cz * sy + sx * sz,
        cy * sz, cx * cz + sx * sy * sz, cx * sy * sz - cz * sx,
        -sy,     cy * sx,                cx * cy,
    )


def _wrap_near(angle: float, ref: float) -> float:
    two_pi = 2.0 * math.pi
    return angle + two_pi * round((ref - angle) / two_pi)


def mat3_to_euler_xyz_rh(m: Mat3, prev: Optional[Vec3] = None) -> Vec3:
    """Decompose a right-handed 3x3 rotation matrix into FBX eOrderXYZ (radians),
    such that Rz(z) * Ry(y) * Rx(x) == m.

    If `prev` (radians) is provided, selects the equivalent branch and 2*pi wrap
    closest to `prev` to keep animation curves smooth across frames.
    """
    m00, m01, m02, m10, m11, m12, m20, m21, m22 = m
    sy = -m20
    if sy >= 1.0 - 1e-6:
        y = math.pi * 0.5
        if prev is not None:
            z = prev[2]
            x = math.atan2(m01, m11) + z
            x = _wrap_near(x, prev[0])
            y = _wrap_near(y, prev[1])
            return (x, y, z)
        return (math.atan2(m01, m11), y, 0.0)
    if sy <= -1.0 + 1e-6:
        y = -math.pi * 0.5
        if prev is not None:
            z = prev[2]
            x = math.atan2(-m01, m11) - z
            x = _wrap_near(x, prev[0])
            y = _wrap_near(y, prev[1])
            return (x, y, z)
        return (math.atan2(-m01, m11), y, 0.0)

    y1 = math.asin(sy)
    x1 = math.atan2(m21, m22)
    z1 = math.atan2(m10, m00)

    if prev is None:
        return (x1, y1, z1)

    px, py, pz = prev
    # Branch 1
    c1x = _wrap_near(x1, px)
    c1y = _wrap_near(y1, py)
    c1z = _wrap_near(z1, pz)
    d1 = (c1x - px) ** 2 + (c1y - py) ** 2 + (c1z - pz) ** 2

    # Branch 2: (x + pi, pi - y, z + pi) represents the exact same rotation
    c2x = _wrap_near(x1 + math.pi, px)
    c2y = _wrap_near(math.pi - y1, py)
    c2z = _wrap_near(z1 + math.pi, pz)
    d2 = (c2x - px) ** 2 + (c2y - py) ** 2 + (c2z - pz) ** 2

    if d2 < d1:
        return (c2x, c2y, c2z)
    return (c1x, c1y, c1z)
