# vmd2fbx

Bake MikuMikuDance (`.vmd`) animations directly into **Mixamo standard humanoid FK skeletons (`.fbx`)** using an **MMD 9.32-faithful** FK / CCD IK / append (付与) evaluator — zero Blender or native SDK dependencies, cross-platform pure Python.

## Features

- **Single `.vmd` input**: Built-in standard + semi-standard MMD humanoid skeleton (`全ての親`, `センター`, `グルーブ`, `腰`, `下半身`, `上半身`/`2`/`3`, `首`, `頭`, `肩P`/`肩`, `腕`/`腕捩`, `ひじ`/`手捩`, `手首`, all 5 fingers, `足`/`ひざ`/`足首`/`つま先`, `足IK親`/`足IK`/`つま先IK`, `足D`/`ひざD`/`足首D`/`足先EX`).
- **MMD 9.32-faithful FK settlement**:
  - Binary VMD 0002 & legacy parser (cp932 names, Bezier interpolation bytes, IK on/off toggle section).
  - Exact MMD 12-step binary-search Bezier curves, MMD slerp, frame time quantization, default frame-0 keys, and fixed-axis projection.
  - Exact deform-layer propagation, post-IK recomputation, append (`q^r`) transforms, and CCD IK solver (convergence early-exit, half-iteration single-axis shortcut, Euler 88° clamp & limit reflection, knee hinge limit).
- **Mixamo T-Pose FK output (Binary FBX 7.4)**:
  - Canonical 65-bone `mixamorig:*` hierarchy in T-Pose (160 cm, right-handed Y-up, +Z front, cm units, BindPose included).
  - Exact MMD A-Pose → Mixamo T-Pose rest-frame retargeting and LH → RH coordinate conversion (`+X` Left, `+Y` Up, `+Z` Front), with twist folding (`腕捩` / `手捩`) and continuous Euler unwrapping.
  - Opens directly in **Blender**, **Unity (Humanoid)**, **Unreal Engine**, and **Maya**.
- **Zero external dependencies**: Pure Python 3.9+ standard library only.

## Installation

```bash
pip install -e .
```

Or run directly without installing:

```bash
python3 -m vmd2fbx dance.vmd dance.fbx
```

## Usage

```bash
# Basic conversion (outputs dance.fbx beside dance.vmd)
vmd2fbx dance.vmd

# Explicit output path and options
vmd2fbx dance.vmd out/dance_mixamo.fbx --start 0 --end 300 --fps 30 --arm-angle 35 --auto-ground
```

### CLI Options

| Option | Default | Description |
| :--- | :--- | :--- |
| `input_vmd` | *(required)* | Input `.vmd` file |
| `output_fbx` | `<input>.fbx` | Output `.fbx` file |
| `--start` | `0` | Start frame |
| `--end` | Last VMD keyframe | End frame |
| `--fps` | `30.0` | Output FBX frame rate |
| `--arm-angle` | `35.0` | MMD reference A-pose arm drop angle in degrees (`0` for T-pose VMDs) |
| `--auto-ground` | `False` | Shift `Hips.Y` by a single global constant so the 2nd-percentile foot sole height sits on `Y = 0` |
| `--take` | Input stem | FBX AnimationStack / take name |
| `-q`, `--quiet` | `False` | Suppress summary output |

### Python API

```python
from vmd2fbx import convert_vmd_to_fbx

anim = convert_vmd_to_fbx("dance.vmd", "dance.fbx")
print(f"Baked {anim.start_frame}..{anim.end_frame} ({anim.matched_tracks} tracks)")
```

## License

MIT

## Dataset processing

See [NatsumiSan dataset pipeline](dataset/README.md) for visibility-aware multi-part baking, multi-actor export and Blender validation.
