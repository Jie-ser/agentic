# 原生 SAM3 图片分割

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
