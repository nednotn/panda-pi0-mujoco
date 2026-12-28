# Panda π0 · 用语言控制双相机机械臂抓取

**把红蓝方块的位置互换，机械臂还能按指令选对目标吗？** 本项目在 MuJoCo 中用 Franka Panda 验证这一问题。π0 根据前视图、腕部图像、机械臂状态和英文指令生成关节动作，把指定颜色的方块放到白盘里。

在 **80 个测试场景、320 次闭环任务**中，机械臂成功抓起目标 **299 次（93.44%）**，最终放置成功 **272 次（85.00%）**，没有抓起错误颜色的方块。

[成功案例](#成功案例) · [评测结果](#评测结果) · [快速体验仿真](#快速体验仿真) · [代码导读](#代码导读) · [运行条件](#运行条件)

## 成功案例

四段动图来自同一测试场景 `seed_000100`。横向看，初始布局相同，只改变颜色指令。纵向看，指令相同，红蓝方块互换位置。

| 抓取红色方块 | 抓取蓝色方块 |
|:---:|:---:|
| Pick up the **red** cube and place it on the plate. | Pick up the **blue** cube and place it on the plate. |
| ![原始布局，夹取右边的红色方块放到白盘](docs/demos/normal-red.gif) | ![原始布局，夹取左边的蓝色方块放到白盘](docs/demos/normal-blue.gif) |
| 原始布局 · 目标在右 | 原始布局 · 目标在左 |
| ![交换布局，夹取左边的红色方块放到白盘](docs/demos/swapped-red.gif) | ![交换布局，夹取右边的蓝色方块放到白盘](docs/demos/swapped-blue.gif) |
| 交换布局 · 目标在左 | 交换布局 · 目标在右 |

动图使用测试时记录的 π0 动作在 MuJoCo 中重新渲染。展示视角便于观察夹爪和白盘，播放约为仿真速度的两倍，首尾有短暂停留。每次回放均逐步核对机器人状态、末端位置和两个方块的位置。

## 评测结果

每个场景包含两种布局，每种布局分别执行红、蓝指令。下表统计 `raw_dataset5` 的全部任务，包括失败案例。

| 布局 | 红色放置成功 | 蓝色放置成功 | 合计 |
| --- | ---: | ---: | ---: |
| 原始 | 67 / 80 | 69 / 80 | 136 / 160（85.00%） |
| 交换 | 66 / 80 | 70 / 80 | 136 / 160（85.00%） |
| **合计** | **133 / 160** | **139 / 160** | **272 / 320（85.00%）** |

80 个场景中有 46 个场景的四条任务全部成功。48 次失败中，21 次未有效抓起，27 次抓起后未能在任务结束时把目标留在盘中。零次抓错只统计错误方块被抓起的情况，不能据此推断所有任务都成功识别了颜色。

- **抓起**要求双侧手指同时接触方块，且方块比初始位置高至少 20 mm。
- **放置**要求最后一步目标方块与盘子接触，且两者中心的水平距离小于 80 mm。详见[环境判定](simulation/pi0_mujoco_grasp/environment.py)。
- **模型**使用 G3 第 25,000 步的权重继续微调，选取新增第 6,000 步的检查点。以上为仿真结果。

## 从示范到闭环控制

1. **采集** · IK 专家在随机场景下生成双相机示范。每帧先记录观测和对应动作，再推进物理仿真。
2. **微调** · 使用 OpenPI、JAX 和 LoRA 微调 π0 的语言主干与动作专家，通过 Flow Matching 学习连续动作序列。
3. **推理** · 每次从噪声开始做 10 次欧拉积分，生成 50 步动作。每步包括 7 个关节的绝对目标角和夹爪开度。
4. **执行** · 执行前 10 步后重新获取双相机图像和机器人状态。每条任务共 168 步，对应 11.2 秒仿真时间。15 Hz 指仿真控制频率，等待推理时仿真暂停。

仓库提供仿真、采集、训练和评测源码。原始示范、训练清单、模型权重、缓存和逐帧记录未公开。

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

## 代码导读

| 环节 | 文件 | 关注点 |
| --- | --- | --- |
| 双相机采集接口 | [panda_sim.py](scripts/panda_sim.py) | 重置、RGB、本体状态、接触与成功判定 |
| 数据检查与转换 | [check_paired100.py](scripts/check_paired100.py)、[paired100.py](scripts/paired100.py) | 按场景分组、检查配对轨迹、生成 LeRobot 数据 |
| π0 模型 | [pi0_g1_core.py](scripts/pi0_g1_core.py) | 动作专家、LoRA、训练目标 |
| 扩大训练与继续微调 | [train_pi0_g3.py](scripts/train_pi0_g3.py)、[train_pi0_raw10k.py](scripts/train_pi0_raw10k.py) | 数据加载、优化器、检查点 |
| 生成动作 | [g1_eval_policy.py](scripts/g1_eval_policy.py)、[raw10k_eval_policy.py](scripts/raw10k_eval_policy.py) | 前缀缓存、10 次欧拉积分、反归一化 |
| 闭环测试 | [run_closed_loop.py](run_closed_loop.py)、[eval_raw10k_raw5.py](scripts/eval_raw10k_raw5.py) | 双 SSH 通道、执行动作、回读观测 |
| 审计 | [audit_closed_loop.py](scripts/audit_closed_loop.py)、[diagnose_grasps.py](scripts/diagnose_grasps.py) | 核对动作和轨迹，测量闭合时的定位误差 |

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
