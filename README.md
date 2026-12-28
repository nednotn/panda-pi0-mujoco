# Panda π0 · 用语言控制双相机机械臂抓取

**把红蓝方块的位置互换，机械臂还能按指令选对目标吗？** 本项目在 MuJoCo 中用 Franka Panda 验证这一问题。π0 根据前视图、腕部图像、机械臂状态和英文指令生成关节动作，把指定颜色的方块放到白盘里。

在 **80 个测试场景、320 次闭环任务**中，机械臂成功抓起目标 **299 次（93.44%）**，最终放置成功 **272 次（85.00%）**，没有抓起错误颜色的方块。

[下载模型并推理](#下载模型并推理) · [成功案例](#成功案例) · [评测结果](#评测结果) · [快速体验仿真](#快速体验仿真) · [代码导读](#代码导读)

## 下载模型并推理

第一次运行请按[独立推理步骤](#独立推理步骤)配置环境。可直接使用合成观测测试，也可加载自己的双相机观测或运行 MuJoCo 闭环。

[v1.0.0 发布页](https://github.com/nednotn/panda-pi0-mujoco/releases/tag/v1.0.0) 提供两份微调参数包，每份约 189 MiB。两次微调均从 G3 第 25,000 步出发，文件名中的步数指后续训练的更新次数。

| 下载 | 验证损失（16 个动作窗口） | 适用场景 |
| --- | ---: | --- |
| [6,000 步](https://github.com/nednotn/panda-pi0-mujoco/releases/download/v1.0.0/panda-pi0-6000.zip) | 0.018129 | 推荐先试。下方四段演示和 320 条闭环评测使用此版本 |
| [9,000 步](https://github.com/nednotn/panda-pi0-mujoco/releases/download/v1.0.0/panda-pi0-9000.zip) | 0.015787 | 本次训练中验证损失最低，尚无同一批 320 条闭环成功率 |

每份压缩包包含 LoRA 和投影层参数、归一化统计、配置、验证摘要、许可与修改说明。需要另行加载官方 **π0 Base**。独立推理入口无需原始数据集、训练清单、SSH 或预计算的提示词。模型仅用于仿真实验，使用和再分发须遵守包内的 Gemma 条款，特别是第 3.2 节和[禁止用途政策](https://ai.google.dev/gemma/prohibited_use_policy)。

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

仓库提供仿真、采集、训练和评测源码。微调参数单独发布在 Releases。原始示范、训练清单、优化器、缓存和逐帧记录未公开。

## 独立推理步骤

### 1. 安装推理环境

以下命令适用于 Linux、Python 3.11、单张 NVIDIA GPU 和兼容的 CUDA 12 驱动。先安装 Git、[uv](https://docs.astral.sh/uv/)、curl 和 unzip。建议预留至少 10 GiB 空闲显存及充足的磁盘空间。若已安装对应版本的 OpenPI，直接激活该环境。

```bash
git clone https://github.com/nednotn/panda-pi0-mujoco.git
cd panda-pi0-mujoco
export GIT_LFS_SKIP_SMUDGE=1
git clone https://github.com/Physical-Intelligence/openpi.git .venv-openpi
(
  cd .venv-openpi
  git checkout 215abfb217dbac7d5f1273282331b9b1866c0479
  uv sync --python 3.11
)
source .venv-openpi/.venv/bin/activate
```

### 2. 下载并校验

在项目根目录执行。将第一行改为 `STEP=9000` 可切换版本。下载失败时请先检查网络和代理设置。

```bash
STEP=6000
URL=https://github.com/nednotn/panda-pi0-mujoco/releases/download/v1.0.0
mkdir -p weights
(
  set -e
  cd weights
  curl -fL --retry 3 -O "$URL/panda-pi0-$STEP.zip"
  curl -fL --retry 3 -O "$URL/SHA256SUMS.txt"
  grep -F "  panda-pi0-$STEP.zip" SHA256SUMS.txt | sha256sum -c -
  unzip -oq "panda-pi0-$STEP.zip"
)
CKPT="weights/panda-pi0-$STEP"
python scripts/infer_pi0.py --checkpoint "$CKPT" --check-only
```

### 3. 生成第一段动作

先用 `nvidia-smi` 选择有足够空闲显存的 GPU。首次运行会通过 OpenPI 下载基座与 PaliGemma 分词器，需要能访问 Google Cloud Storage。可安装 gsutil 辅助下载，或通过 `--base /absolute/path/to/pi0_base/params` 指向已有基座，该目录应含 `_METADATA`。分词器仍需可用，缓存位置由 `OPENPI_DATA_HOME` 控制。

```bash
export CUDA_VISIBLE_DEVICES=0  # 换成自己的可用卡号
python scripts/infer_pi0.py --checkpoint "$CKPT" --smoke --output smoke.npy
```

看到 `(50, 8) finite` 表示成功完成一次前向推理。`--smoke` 使用黑色图像和均值状态，仅检查模型能否运行。

**使用自己的观测**时，准备单帧 `obs.npz`，包含 `front` 和 `wrist` 两张 RGB 图（各为 uint8，256×256×3）以及浮点向量 `state`（7 个关节角，单位 rad，最后一维为夹爪开度，0 闭合、1 张开）。输入原始值，脚本负责归一化。示例保存方式为 `np.savez("obs.npz", front=front, wrist=wrist, state=state)`。

```bash
python scripts/infer_pi0.py --checkpoint "$CKPT" --input obs.npz --color blue --output actions.npy
```

支持 `red` 和 `blue` 两条固定指令。输出为 50 步绝对关节目标和夹爪开度，未经执行器限幅。单帧推理不会控制机器人。

### 4. 可选 · 在同一台机器上运行 MuJoCo 闭环

在上面的推理环境内安装仿真依赖并准备网格。桌面环境可使用默认图形后端，无显示器的 Linux 主机可在驱动支持时设置 `MUJOCO_GL=egl`。

```bash
uv pip install --python "$VIRTUAL_ENV/bin/python" mujoco==2.3.7
python simulation/scripts/setup_model.py
python scripts/infer_pi0.py --checkpoint "$CKPT" --simulate --scene 100 --color red --gif red.gif --output red.npy
python scripts/infer_pi0.py --checkpoint "$CKPT" --simulate --scene 100 --swap --color blue --gif blue.gif --output blue.npy
```

每次执行 10 步后重新观测，最终保存 168 条模型指令并打印目标是否在盘中。可省略 `--gif` 减少渲染时间。下方是历史分布式评测的回放，硬件和渲染差异可能影响单次结果。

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
| 独立推理 | [infer_pi0.py](scripts/infer_pi0.py) | 校验发布包、单帧预测、本地仿真 |
| 双相机采集接口 | [panda_sim.py](scripts/panda_sim.py) | 重置、RGB、本体状态、接触与成功判定 |
| 数据检查与转换 | [check_paired100.py](scripts/check_paired100.py)、[paired100.py](scripts/paired100.py) | 按场景分组、检查配对轨迹、生成 LeRobot 数据 |
| π0 模型 | [pi0_g1_core.py](scripts/pi0_g1_core.py) | 动作专家、LoRA、训练目标 |
| 扩大训练与继续微调 | [train_pi0_g3.py](scripts/train_pi0_g3.py)、[train_pi0_raw10k.py](scripts/train_pi0_raw10k.py) | 数据加载、优化器、检查点 |
| 生成动作 | [g1_eval_policy.py](scripts/g1_eval_policy.py)、[raw10k_eval_policy.py](scripts/raw10k_eval_policy.py) | 前缀缓存、10 次欧拉积分、反归一化 |
| 闭环测试 | [run_closed_loop.py](run_closed_loop.py)、[eval_raw10k_raw5.py](scripts/eval_raw10k_raw5.py) | 双 SSH 通道、执行动作、回读观测 |
| 审计 | [audit_closed_loop.py](scripts/audit_closed_loop.py)、[diagnose_grasps.py](scripts/diagnose_grasps.py) | 核对动作和轨迹，测量闭合时的定位误差 |

## 原始分布式评测环境

以下内容仅适用于复用原训练及批量评测环境。使用上面的独立入口可跳过本节。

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
