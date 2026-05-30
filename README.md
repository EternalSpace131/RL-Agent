# Hollow Knight AI

一个用于《空洞骑士》Boss 战的强化学习智能体实验项目。项目通过 Hollow Knight Modding API 在游戏内采集状态，用本地 TCP socket 把状态发送给 Python；Python 侧使用 Dueling DQN 做动作决策，并可融合 YOLO 视觉状态识别和 LSTM World Model 的预测特征。

当前主要目标是让智能体在 Hornet Boss 1 战斗中学习移动、攻击、冲刺和施法策略。

## 项目结构

```text
hollow-knight-ai/
├── hooks/
│   ├── mod.cs                 # 当前 DQN 训练链路使用的 Hollow Knight Mod hook
│   └── myfirstmod1.cs          # 采集更完整物理/状态数据的 hook 草稿
│
├── python_agent/
│   ├── train.py                # 强化学习主入口：socket server + DQN 训练循环
│   ├── dqn_agent.py            # Dueling DQN agent、经验回放、epsilon 衰减
│   ├── dqn_model.py            # Dueling DQN MLP 网络
│   │
│   ├── yolo/
│   │   ├── yolo_model.py       # 加载 YOLO 权重并预测 Boss 状态类别
│   │   ├── train_yolo.py       # YOLO 训练脚本
│   │   ├── collector_yolo.py   # YOLO 数据采集脚本
│   │   └── yoloAI/...          # YOLO 训练输出与权重
│   │
│   └── world/
│       ├── model.py            # BossWorldModel，LSTM 状态分类模型
│       ├── train_physics.py    # World Model / 物理预测训练脚本
│       ├── dataset.py          # jsonl 训练数据加载与归一化
│       ├── config.py           # 状态字段、动作字段、归一化范围和训练超参
│       ├── visualize.py        # World Model 可视化验证
│       ├── dataset/            # Boss 状态与 YOLO 数据
│       ├── training_data/      # World Model 训练数据
│       └── physics_non_boss/   # 非 Boss 场景的物理模型实验
```

## 运行原理

1. Python 先启动本地 socket server，监听 `127.0.0.1:54321`。
2. Hollow Knight Mod 启动后连接 Python，并约每 `0.1s` 发送一次游戏状态。
3. `python_agent/train.py` 将游戏状态归一化为 20 维物理状态。
4. 训练时额外拼接：
   - YOLO 预测的 8 维 Boss 视觉状态 one-hot；
   - World Model 预测的 8 维 Boss 行为状态 one-hot。
5. 单帧状态共 36 维，DQN 使用 4 帧堆叠，因此网络输入为 144 维。
6. DQN 输出 13 个动作之一，并通过 `pynput` 模拟键盘输入控制角色。
7. 根据 Boss 掉血、玩家掉血、胜负结果和动作合理性计算 reward，写入经验回放并在线训练。

## 动作空间

| ID | 动作 |
| --- | --- |
| 0 | 不动 / 停止移动 |
| 1 | 跳跃 |
| 2 | 普通攻击 |
| 3 | 冲刺 |
| 4 | 向右移动 |
| 5 | 向左移动 |
| 6 | 向右攻击 |
| 7 | 向左攻击 |
| 8 | 向上攻击 |
| 9 | 向下攻击 |
| 10 | 火球 |
| 11 | 尖叫 |
| 12 | 下砸 |

默认键位在 `python_agent/train.py` 中定义：

```text
A/D: 左右移动
W/S: 上下方向
J: 攻击
K: 跳跃
L: 冲刺
U: 施法
```

## 环境准备

### 1. Hollow Knight Mod 环境

先按 Hollow Knight Modding API 的流程创建 Mod 项目，并引用项目需要的依赖，例如：

- `Modding`
- `UnityEngine`
- `Newtonsoft.Json`
- `HutongGames.PlayMaker`

然后把 `hooks/mod.cs` 中的代码放入 Mod 项目并构建。游戏启动时，Mod 会尝试连接 `127.0.0.1:54321`，所以需要先启动 Python 训练脚本。

### 2. Python 环境

建议使用虚拟环境：

```bash
cd python_agent
python -m venv .venv
.venv\Scripts\activate
```

安装依赖：

```bash
pip install torch numpy matplotlib opencv-python mss pynput ultralytics
```

`yolo/yolo_model.py` 当前通过 `torch.hub.load("ultralytics/yolov5", ...)` 加载 YOLOv5 自定义权重。首次运行时可能需要联网下载 YOLOv5 hub 代码。

## 开始训练 DQN

在 `python_agent` 目录下启动训练：

```bash
cd python_agent
python train.py
```

启动后脚本会：

- 监听 `127.0.0.1:54321`；
- 尝试加载 `best_model.pth` 作为 DQN 初始权重；
- 尝试加载 `yolo/yoloAI/hornet_v1_run/weights/best.pt`；
- 尝试加载 `world/boss_model_ep20.pth`；
- 等待游戏中的 Hornet Boss 出现后开始 episode；
- 保存 `best_model.pth`、`checkpoint_*.pth`、`rewards_history.txt` 和 `epsilon_state.txt`。

如果 YOLO 或 World Model 加载失败，主训练脚本会继续运行，并把对应增强特征置为 0。

## 训练辅助模型

### YOLO Boss 状态识别

相关文件在 `python_agent/yolo/`：

```bash
cd python_agent/yolo
python train_yolo.py
```

`collector_yolo.py` 用于采集 YOLO 格式数据，默认监听 `127.0.0.1:5005`，并将图片与标签保存到 `data/hornet_fsm.pkl/images` 和 `data/hornet_fsm.pkl/labels`。当前仓库里主要保留了 Python 侧采集逻辑；对应的游戏端截图发送 hook 需要另行接入。

### World Model / 物理预测

相关文件在 `python_agent/world/`：

```bash
cd python_agent/world
python train_physics.py
```

该脚本从 `training_data/*.jsonl` 读取序列数据，训练 LSTM 根据过去状态和动作预测下一帧状态。训练过程会周期性保存模型，并在 `training_logs/` 中输出预测曲线预览图。

## 数据与模型文件

仓库中包含一些实验数据和模型输出：

- `python_agent/world/dataset/*.json`、`*.jsonl`：Boss 状态、YOLO 或世界模型训练数据；
- `python_agent/world/training_data/*.jsonl`：World Model 训练数据；
- `python_agent/world/*.pth`：World Model 权重；
- `python_agent/yolo/yoloAI/hornet_v1_run/weights/*.pt`：YOLO 权重；
- `python_agent/yolo/yoloAI/hornet_v1_run/results.csv`：YOLO 训练结果。

这些文件通常体积较大。如果后续要开源或长期维护，建议把权重、日志、截图和 `__pycache__/` 加入 `.gitignore`，只保留必要的小样本数据和脚本。

## 注意事项

- 需要先运行 `python_agent/train.py`，再进入游戏并加载 Mod，否则 Mod 连接 socket 会失败。
- `train.py` 中的模型路径和输出路径是相对 `python_agent` 目录写的，建议始终从 `python_agent` 目录启动。
- 当前训练脚本会直接模拟键盘输入，请确认游戏窗口处于可控状态，避免按键作用到其他窗口。
- 当前项目仍是实验性质，reward shaping、动作持续时间、状态字段和模型融合方式都可以继续迭代。


