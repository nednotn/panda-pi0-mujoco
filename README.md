# Panda π0 · 双相机语言条件抓取

在 MuJoCo 中控制 Franka Panda，按照英文指令选择红色或蓝色方块并放到盘中。前视和腕部图像、关节状态和语言指令共同用于预测动作。评测把同一场景的红蓝位置互换，再分别执行两条指令，检查策略能否随目标改变。

本仓库归档 MuJoCo 场景、IK 专家、轨迹采集、模型训练和闭环评测代码。原始示范、训练清单、模型权重、缓存、逐帧记录和实验输出均不随仓库发布。

## 快速体验仿真

在 Ubuntu 桌面使用 Python 3.10。以下命令下载并校验 Panda 几何网格，运行 CPU 脚本策略。该演示不需要训练数据或 π0 权重。详细参数见 [仿真说明](simulation/README.md)。

```bash
cd simulation
python3 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
python scripts/setup_model.py
python main.py
```

从 [环境类](simulation/pi0_mujoco_grasp/environment.py) 和 [IK 专家](simulation/pi0_mujoco_grasp/expert_policy.py) 阅读仿真控制，再查看 [采集脚本](simulation/pi0_mujoco_grasp/collect_dataset.py)。场景的机器人网格来自 [MuJoCo Menagerie](https://github.com/google-deepmind/mujoco_menagerie)，保留了[上游许可](simulation/models/franka_emika_panda/LICENSE)。仿真包另含 ROS 2 入口，下面的 π0 评测走 SSH。

## 从哪里开始读

| 环节 | 文件 | 关注点 |
| --- | --- | --- |
| 双相机采集接口 | [panda_sim.py](scripts/panda_sim.py) | 重置、RGB、本体状态、接触与成功判定 |
| 数据检查与转换 | [check_paired100.py](scripts/check_paired100.py)、[paired100.py](scripts/paired100.py) | 按场景分组、检查配对轨迹、生成 LeRobot 数据 |
| π0 模型 | [pi0_g1_core.py](scripts/pi0_g1_core.py) | 动作专家、LoRA、训练目标 |
| 扩大训练与继续微调 | [train_pi0_g3.py](scripts/train_pi0_g3.py)、[train_pi0_raw10k.py](scripts/train_pi0_raw10k.py) | 数据加载、优化器、检查点 |
| 生成动作 | [g1_eval_policy.py](scripts/g1_eval_policy.py)、[raw10k_eval_policy.py](scripts/raw10k_eval_policy.py) | 前缀缓存、10 次欧拉积分、反归一化 |
| 闭环测试 | [run_closed_loop.py](run_closed_loop.py)、[eval_raw10k_raw5.py](scripts/eval_raw10k_raw5.py) | 双 SSH 通道、执行动作、回读观测 |
| 审计 | [audit_closed_loop.py](scripts/audit_closed_loop.py)、[diagnose_grasps.py](scripts/diagnose_grasps.py) | 核对动作和轨迹，测量闭合时的定位误差 |

## 实验协议与结果

历史实验从 G3 第 25,000 步继续训练，评测选取新增 6,000 步的权重。每次生成 50 步，执行前 10 步后重新观测。每个动作包含 7 个绝对关节目标和 1 个夹爪开度。每条任务 168 步，按仿真时间为 15 Hz。推理等待期间物理仿真暂停，实际墙钟频率取决于计算和通信延迟。

| raw_dataset5 | 成功放置 | 成功率 |
| --- | ---: | ---: |
| 原始布局 | 136 / 160 | 85.00% |
| 交换布局 | 136 / 160 | 85.00% |
| 总计 | 272 / 320 | 85.00% |

80 个场景各执行两种布局、两种颜色。双指同时接触目标且相对初始高度上升至少 20 mm 计为抓起，共 299 / 320。最终放置以最后一步的环境判定为准。未记录到抓起错误颜色的事件。以上是历史仿真结果，不代表真机性能。

## 运行条件

- Windows 调度端使用 Python、NumPy 和 OpenSSH。配置本机 SSH 别名 `my_vm` 与 `linux-server`，私钥仅保存在本机。
- MuJoCo 端使用上面的 `simulation/` 目录及其 `.venv`。设置 `PANDA_VM_ROOT` 为该目录在虚拟机上的绝对路径。其内的 `scripts/panda_sim.py` 应和调度端同名脚本保持一致。
- 训练和推理端使用 Linux、Python 3.11、JAX、Flax、Optax 和 [OpenPI](https://github.com/Physical-Intelligence/openpi)。训练脚本使用项目目录下的 `pi_setup/runtime` 环境，原始数据转换使用 LeRobot 0.4.4。保留 `panda_smolvla.py` 供转换程序复用。
- 训练启动脚本依赖事先构建的清单、归一化统计和缓存路径。评测脚本核对历史模型、数据清单与源文件摘要，不能直接套用任意新数据。新实验需生成对应的清单和配置。

### 本地检查

```powershell
python -B scripts/watch_pi0.py --help
python -m compileall -q scripts run_closed_loop.py panda_smolvla.py
```

### 复用原实验环境

在 Windows PowerShell 中按自己的部署路径设置以下变量。批量评测需要原有数据和模型。选择有足够可用显存且获准使用的 GPU，下面以 3 号为例。

```powershell
$env:PANDA_VM_ROOT = "/home/robot/pi0_mujoco_grasp"
$env:PANDA_SERVER_ROOT = "/home/robot/vla_project"
$env:PANDA_RAW5 = "D:\vla_transfer\raw_dataset5"
$env:EVAL_GPU = "3"
python -u scripts/eval_raw10k_raw5.py
```

评测结果写入本地 `reports/closed_loop/`。单场景可视化入口 `scripts/watch_pi0.py` 依赖评测生成的 protocol.json 和虚拟机图形桌面。Viewer 入口尚未完成端到端验证。
