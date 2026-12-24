"""vmd2fbx: Bake MMD (.vmd) animations into Mixamo standard humanoid FK skeletons (.fbx)."""
from __future__ import annotations

from pathlib import Path
from typing import Optional, Union

from .fbx_writer import write_fbx
from .retarget import BakedMixamoAnimation, bake_vmd_to_mixamo
from .standard_mmd import DEFAULT_ARM_ANGLE_DEG
from .vmd import VmdMotion, load_vmd

__version__ = "0.1.0"
__all__ = [
    "__version__",
    "VmdMotion",
    "BakedMixamoAnimation",
    "load_vmd",
    "bake_vmd_to_mixamo",
    "write_fbx",
    "convert_vmd_to_fbx",
]


def convert_vmd_to_fbx(
    vmd_path: Union[str, Path],
    fbx_path: Union[str, Path],
    *,
    start_frame: int = 0,
    end_frame: Optional[int] = None,
    fps: float = 30.0,
    arm_angle_deg: float = DEFAULT_ARM_ANGLE_DEG,
    auto_ground: bool = False,
    take_name: Optional[str] = None,
) -> BakedMixamoAnimation:
    """Load a .vmd file, evaluate MMD FK/IK/append, retarget to Mixamo T-Pose, and write .fbx."""
    vmd_p = Path(vmd_path)
    motion = load_vmd(vmd_p)
    anim = bake_vmd_to_mixamo(
        motion,
        start_frame=start_frame,
        end_frame=end_frame,
        fps=fps,
        arm_angle_deg=arm_angle_deg,
        auto_ground=auto_ground,
    )
    write_fbx(fbx_path, anim, take_name=take_name or vmd_p.stem)
    return anim
