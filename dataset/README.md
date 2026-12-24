# NatsumiSan 分段动作处理

在仓库根目录运行。使用 Python 3.9+ 和 Blender 4.5。输入根目录应包含 manifest.jsonl、raw/actions.json、raw/motions.zip、private 和 src/motion.py。仅传入可信的数据集，导出标答时会运行其中的 motion.py。每次用新的输出目录，程序拒绝覆盖已有分组。

```bash
ROOT=/path/to/NatsumiSan_Video2Blend
BLENDER=/path/to/blender
python3 -m unittest discover -s tests
python3 -m vmd2fbx.dataset "$ROOT" audit --plan
python3 -m vmd2fbx.dataset "$ROOT" samples --groups natsumi-060 natsumi-031 --layers --blender "$BLENDER"
```

省略 --groups 时按 manifest 中的 group 去重处理。省略 --blender 可仅生成 FBX 与时间轴。--plan 只做元数据和显隐检查。--config 可指定自定义映射文件。所有帧号均从 0 开始，30 fps，区间含首尾。

## 两类输出

- reference.blend 和 gold.json 用于单条或多人评测。每个演员一条动作，分段分别求解 FK/IK，按原始帧号选取。硬切前一帧使用常量插值。原白模来自 natsumi-001 的 Mannequin，只复用网格和蒙皮权重。按 0.83 比例缩放后，根据源和目标骨骼静止位置对顶点做加权修正。没有相机、音轨或渲染。
- --layers 额外导出各段的完整可见区间和 layers.blend，保留重叠的模型，在视口和渲染中按 VMD 显隐。分层场景用于复核，不能直接按骨架数量计算舞者人数。
- timeline.json 列出原始文件、实际使用区间、重叠段、选取方法和末帧保持长度。validation.json 记录重开文件后的髋部误差、帧数、角色数和旧新近静止区间索引。采样沿用原评测的 121 个时间点与 14 个关节，若相邻采样中所有关节的归一化位移均小于 0.003，记为近静止。

## 分组和切点

natsumi.json 的 actors 外层为同时出现的舞者，内层为该舞者按时间排列的 VMD 编号。例如 [[241,242]] 对应 Drama，[[88],[89],[90],[91]] 对应 Rollin'。编号来自 motions.zip 的 body 目录。APT. 选 SMOOTH，Midas Touch 选 2.0 SUPER SMOOTH，Miniskirt 选双段版，POP! 和 Wife 只取主舞者。道具、面部及相机不进入人体轨迹。

重叠区默认以区间中点硬切，首个新段帧为 floor((新段起帧 + 旧段末帧 + 1) / 2)。这是单人评测的候选切点。对照原视频复核后，可在分组中添加 "cuts": {"0": [2713]}，键为从零开始的演员编号，值依次为后续各段的首帧。允许切到旧段末帧的下一帧。若时间轴缺帧、次序错误、同一文件有多个不连续可见区间或切点越界则停止。Paradinha 的前 154 帧显式隐藏，旧版评测仍会在隐藏期间采样骨架。多角色中提前结束的轨迹保持末姿，记录在 held_tail。

## 验证范围

2026-12-24 检查了 70 个动作组、134 个任务。以下 13 组完成全帧烘焙和 Blender 4.5.17 重开采样。

```text
001 010 013 028 031 032 033 037 040 041 044 060 066
```

共 765 个髋部位置检查点，最大导入误差 0.000341 mm 以内。Drama 原采样间隔 50–73 连续近静止，新结果为 0。Drama 和 Next Level 的分层场景通过 28 个显隐边界检查。数值检查衡量传输和时间轴的一致性，尚未逐镜头确认主舞者或与 MMD 原生解算逐关节比对。
