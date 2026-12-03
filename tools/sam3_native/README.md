# 原生 SAM3 图片分割与视频跟踪

这是 agent 的离线图片分析入口，在独立 `sam3-native` 环境中使用已有原生权重。
它不需要把 PyTorch 或 NumPy 1.x 安装到 RoboSimStudio 环境，也不替换项目原有的 Transformers 策略接口。

服务器入口：

```bash
/xs-train-nas/LingXiTeam/workspace/msh/my_code/spj/tools/bin/sam3-segment \
  --image /图片的绝对路径.png \
  --prompt 'red cube' \
  --prompt 'robot arm' \
  --output /xs-train-nas/LingXiTeam/workspace/msh/my_code/spj/data/segmentation/新结果目录
```

`--image` 和 `--prompt` 可重复；同一进程加载模型一次，同一图片只编码一次。
优先使用英文物体描述。`--threshold` 默认 0.5，`--max-results` 默认 20。
输出目录必须位于 `SPJ_ROOT` 内且尚不存在，避免覆盖结果。

输出包括总 `result.json`，每个图片/提示词组合的分数和像素坐标框、独立二值 mask、union mask、透明着色叠加图及 `masks.npz`。
没有检测结果时 count 为 0，不伪造掩码。模型加载时检查图像 detector 没有缺失权重；仅允许跳过明确关闭的交互 SAM2 分支参数，并在结果中记录。GPU 不可用时直接报错，不静默切换 CPU。

服务器包装入口固定使用物理 GPU 7，进程内为 `cuda:0`，不会调用其他显卡或联网下载权重。
运行前查看 GPU 7 的占用。SAM3 输出是二维分割，不是三维几何、材料参数或物理正确性的证明。

完整环境、权重来源与验证记录见项目根目录 `project.md` 和服务器 `spj/logs/`。

## 离线视频跟踪

```bash
/xs-train-nas/LingXiTeam/workspace/msh/my_code/spj/tools/bin/sam3-track \
  --video /视频的绝对路径.mp4 \
  --prompt 'cloth' \
  --sample-fps 5 \
  --output /xs-train-nas/LingXiTeam/workspace/msh/my_code/spj/data/tracking/新结果目录
```

原生 SAM3 detector + tracker 严格加载同一份本地 checkpoint，仅使用 GPU 7。
每次调用一个英文提示词，可跟踪多个匹配实例。对象 ID 由时序模型维护，未用逐帧独立分割冒充跟踪。
默认每秒采样 5 帧、图像宽度限制 960（不放大）、最多 600 帧；超过帧预算会报错，不静默截断。
`--start` / `--duration` 以秒指定分析片段；`--max-frames` 可显式增加预算。快速运动或遮挡应提高采样率。

输出包括：

- `overlay.mp4`：按原采样时间尺度播放的对象编号与掩码叠加录像。
- `frames/`、`frame-map.json`：采样图和原视频帧号/时间映射。
- `masks/`：每帧压缩 NPZ，包含 object_ids、masks、scores，使用 allow_pickle=False 读取。
- `overlays/`、`contact-sheet.jpg`：逐帧叠加图与关键帧联系表。
- `trajectories.csv`：每个实例的二维质心、像素框、面积、分数和原视频时间。
- `result.json`：逐帧实例、ID 出现区间、内部缺失帧、耗时与峰值显存。

视频解码使用 OpenCV，帧时间按原帧号 / 声明 FPS 计算，非精确 VFR 时间戳。
遮挡、离画和重新出现可能导致漏检或 ID 变化；缺失帧会保留，不能把模型 ID 当成身份真值。
轨迹是二维的，不表示三维位姿或物理接触。

## 参考视频与仿真录像对比

分别运行 sam3-track 后，明确选择两边对应的对象 ID：

```bash
/xs-train-nas/LingXiTeam/workspace/msh/my_code/spj/tools/bin/sam3-compare-tracks \
  --reference /参考跟踪结果/result.json --reference-id 0 \
  --simulation /仿真跟踪结果/result.json --simulation-id 0 \
  --output /xs-train-nas/LingXiTeam/workspace/msh/my_code/spj/data/tracking/新对比目录
```

输出逐帧掩码 IoU、归一化质心偏差、面积比和图像对比表。以原视频时间轴就近匹配，
不自动加速、拉伸或重映射动作时序。只有明确知道两段开始时间不同，才指定
`--simulation-time-offset`（加到仿真时间上的秒数）。缺失目标与不匹配时间单独计数，不作为零误差。
两边需为校准后的对应相机且画面比例接近；分辨率不同会就近缩放 mask。
这些指标衡量二维模型掩码的一致性，不能当作三维重建准确率。
