# ELF3 平地低速直走专家 v1

本版本固定使用第 5000 轮的策略，适用速度指令为 `0.25–0.50 m/s`。模型来自 `Dec07_10-40-25_walk_hip_roll_5deg_from4500`，从第 4500 轮续训 500 轮，髋部 X 轴免罚范围为 ±5°。

[模型权重](./model_5000.pt)、[训练配置快照](./run_metadata.json)和[校验清单](./SHA256SUMS)保存在同一目录。[mjlab 播放脚本](../../legged_gym/scripts/play_elf3_mjlab.py)默认加载本版本。

## mjlab 平地验证

每档速度从默认姿态运行一次，共 12 秒。三次均未触发机身高度或倾斜终止阈值。负横向位移表示向世界坐标的负 Y 方向偏移。

| 速度指令（m/s） | 前向位移（m） | 横向位移（m） |
|---:|---:|---:|
| 0.250 | 3.274 | −0.155 |
| 0.375 | 4.466 | −0.157 |
| 0.500 | 5.639 | −0.133 |

从本机工作区启动窗口。

```bash
cd /home/kim/isaacgym && \
PYTHONPATH="$HOME/.local/share/elf3-mjlab/py310" MUJOCO_GL=glfw \
/usr/bin/python3 -u legged_gym-master/legged_gym/scripts/play_elf3_mjlab.py
```

默认速度为 `0.375 m/s`。可用 `--speed` 指定速度，或加 `--headless --seconds 12` 进行无窗口测试。
