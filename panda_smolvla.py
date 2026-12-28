#!/usr/bin/env python3
"""Franka Panda 双相机红蓝方块任务，适配 LeRobot 0.4.4。

# 首次传输可在 Ubuntu 虚拟机中运行 python3 panda_smolvla.py upload
# 上传只需要 Python 3.10+ 与 SSH，传输前检查 seed 配对，传输后校验 SHA-256。已有同名文件内容不同时停止。
# 在服务器上运行下列命令。
conda activate smolvla
cd ~/vla_project
# run 已包含数据检查和转换。需要单独检查时，可以先运行 python panda_smolvla.py check
# 选定服务器已分配的一张卡后，以下命令自动转换并微调。
CUDA_VISIBLE_DEVICES=0 python -u panda_smolvla.py run
# 若有已保存的检查点，沿用原参数并将 run 改成 resume。
# 只转换可用 prepare。通过 --help 查看路径和其它选项。
# 若首次保存前中断，重新 run 时用 --out outputs/panda_retry 以保留已有日志。
# 已缓存权重时可设置 HF_HUB_OFFLINE=1，手动下载时使用 --base 和 --vlm 指定两个模型目录。
# 默认将 80 个 seed 按 64/8/8 分组。front 对应 camera1，wrist 对应 camera2。
# 动作维持 7 个绝对关节角和 1 个夹爪开度。窗口长度 50，15 Hz。
# 日志保存在输出目录 metrics.jsonl。第 100 步、每 1000 步与结束时验证并保存。
# checkpoints/best 依据固定抽样的验证集流匹配损失选择。checkpoints/last 用于恢复。
# 两者下的 pretrained_model 含模型和处理器。抓取成功率需要在 MuJoCo 另行闭环评测。
"""

from __future__ import annotations

import argparse
import hashlib
import importlib.metadata
import json
import math
import os
import random
import re
import shutil
import tempfile
import time
from pathlib import Path

FPS, T, DIM, CHUNK = 15, 168, 8, 50
COLORS = ("red", "blue")
CAMS = {"front": "observation.images.camera1", "wrist": "observation.images.camera2"}
STATE = "observation.state"
ACTION = "action"
SPLIT_SEED = 42
BASE = "lerobot/smolvla_base"
VLM = "HuggingFaceTB/SmolVLM2-500M-Video-Instruct"


def require(ok, msg):
    if not ok:
        raise ValueError(msg)


def dump(path, obj):
    path.write_text(json.dumps(obj, ensure_ascii=False, indent=2, allow_nan=False) + "\n", encoding="utf-8")


def digest(path):
    h = hashlib.sha256()
    with path.open("rb") as f:
        for block in iter(lambda: f.read(2**20), b""):
            h.update(block)
    return h.hexdigest()


def scalar(arr):
    x = arr.item()
    return x.decode("utf-8") if isinstance(x, bytes) else x


def read_episode(path, seed, color):
    import numpy as np

    try:
        with np.load(path, allow_pickle=False) as z:
            # 只读取所需字段，且每个大数组仅解码一次。
            e = {k: z[k] for k in ("front", "wrist", "state", "action", "timestamps", "sim_times")}
            meta = {k: scalar(z[k]) for k in ("seed", "target_color", "task", "fps", "success")}
        require(meta["seed"] == seed and meta["target_color"] == color, "文件名与 seed 或颜色不一致")
        require(meta["success"] is True and meta["fps"] == FPS, "轨迹未成功或 fps 不等于 15")
        task = meta["task"].strip()
        tokens = set(re.findall("[a-z]+", task.lower()))
        require(tokens.intersection(COLORS) == {color}, f"语言指令与颜色不符 {task!r}")
        for key in CAMS:
            im = e[key]
            require(
                im.shape == (T, 256, 256, 3) and im.dtype == np.uint8,
                f"{key} 应为 (168,256,256,3) uint8，实际 {im.shape} {im.dtype}",
            )
            require(im.max() > im.min(), f"{key} 所有像素完全相同")
        for key in ("state", "action"):
            x = e[key]
            require(
                x.shape == (T, DIM) and x.dtype == np.float32 and np.isfinite(x).all(),
                f"{key} 应为有限的 (168,8) float32",
            )
            require(x[:, -1].min() >= -1e-4 and x[:, -1].max() <= 1.0001, f"{key} 夹爪超出 [0,1]")
        for key in ("timestamps", "sim_times"):
            t = e[key]
            require(
                t.shape == (T,) and np.isfinite(t).all() and (np.diff(t) > 0).all(),
                f"{key} 必须是长度 168 且严格递增的有限序列",
            )
        # 物理仿真步长离散化可能使 sim_times 与 15 Hz 控制时钟略有差别。
        require(
            np.allclose(np.diff(e["timestamps"]), 1 / FPS, rtol=0, atol=0.003),
            "timestamps 间隔与 15 Hz 不符，请核对采集时间基准",
        )
        e["task"] = task
        return e
    except Exception as exc:
        raise ValueError(f"{path} 检查失败，{exc}") from exc


def scan(raw, expected):
    require(raw.is_dir(), f"未找到原始数据目录 {raw}，可用 --raw 指定")
    pairs = {}
    for p in sorted(raw.glob("seed_*")):
        m = re.fullmatch(r"seed_(\d+)", p.name)
        if not p.is_dir() or m is None:
            continue
        seed = int(m[1])
        require(seed not in pairs, f"重复的 seed {seed}")
        require(
            {f.name for f in p.glob("*.npz")} == {"red.npz", "blue.npz"},
            f"{p} 应各有一个 red.npz 和 blue.npz",
        )
        pairs[seed] = p
    require(
        len(pairs) == expected and expected >= 3,
        f"发现 {len(pairs)} 对，预期 {expected} 对。请检查传输进度及 --raw",
    )
    seeds = sorted(pairs)
    random.Random(SPLIT_SEED).shuffle(seeds)
    n = max(1, round(len(seeds) * 0.1))
    splits = {"train": sorted(seeds[2 * n :]), "val": sorted(seeds[n : 2 * n]), "test": sorted(seeds[:n])}
    manifest = {
        "schema": 1,
        "split_seed": SPLIT_SEED,
        "fps": FPS,
        "frames": T,
        "cameras": CAMS,
        "splits": splits,
        "files": {},
    }
    for i, seed in enumerate(sorted(pairs), 1):
        for c in COLORS:
            f = pairs[seed] / (c + ".npz")
            # 对文件内容做指纹校验，禁止重跑时复用另一份数据的统计量。
            manifest["files"][str(seed) + "/" + c] = [str(f.relative_to(raw)), digest(f)]
        if i % 10 == 0 or i == len(seeds):
            print(f"文件校验 {i}/{len(seeds)} 对", flush=True)
    for name, ids in splits.items():
        print(f"{name}  {len(ids)} 个场景，{2 * len(ids)} 条轨迹，{2 * T * len(ids)} 帧")
    return manifest


def path_for(raw, manifest, seed, color):
    return raw / manifest["files"][str(seed) + "/" + color][0]


def features():
    names = [f"joint_{i + 1}" for i in range(7)] + ["gripper"]
    return {
        STATE: {"dtype": "float32", "shape": (DIM,), "names": names},
        ACTION: {"dtype": "float32", "shape": (DIM,), "names": names.copy()},
        **{
            key: {"dtype": "image", "shape": (256, 256, 3), "names": ["height", "width", "channels"]}
            for key in CAMS.values()
        },
    }


def open_split(root, name):
    from lerobot.datasets.lerobot_dataset import LeRobotDataset

    return LeRobotDataset(
        repo_id="local/panda_" + name,
        root=root / name,
        delta_timestamps={ACTION: [i / FPS for i in range(CHUNK)]},
    )


def convert_split(raw, root, manifest, name):
    from lerobot.datasets.lerobot_dataset import LeRobotDataset

    ids = manifest["splits"][name]
    ds = LeRobotDataset.create(
        repo_id="local/panda_" + name,
        root=root / name,
        fps=FPS,
        features=features(),
        robot_type="franka_panda",
        use_videos=False,
        image_writer_threads=4,
    )
    try:
        for i, seed in enumerate(ids, 1):
            for color in COLORS:
                e = read_episode(path_for(raw, manifest, seed, color), seed, color)
                for t in range(T):
                    ds.add_frame(
                        {
                            STATE: e["state"][t],
                            ACTION: e["action"][t],
                            "task": e["task"],
                            **{key: e[src][t] for src, key in CAMS.items()},
                        }
                    )
                ds.save_episode()
                del e
            print(f"转换 {name} {i}/{len(ids)} 对，seed={seed}", flush=True)
    finally:
        ds.stop_image_writer()
        ds.finalize()


def verify(raw, root, manifest):
    import numpy as np

    for name, ids in manifest["splits"].items():
        ds = open_split(root, name)
        require(
            ds.num_episodes == 2 * len(ids) and len(ds) == 2 * T * len(ids) and ds.fps == FPS,
            f"{name} 的轨迹数、帧数或频率异常",
        )
        for key in (STATE, ACTION):
            for k in ("mean", "std"):
                x = np.asarray(ds.meta.stats[key][k])
                require(x.shape == (DIM,) and np.isfinite(x).all(), f"统计量 {key}.{k} 无效")
        for i, c in enumerate(COLORS):
            e = read_episode(path_for(raw, manifest, ids[0], c), ids[0], c)
            x = ds[i * T]
            require(x["task"] == e["task"], "回读任务文本不一致")
            np.testing.assert_allclose(x[STATE].numpy(), e["state"][0], atol=1e-6)
            np.testing.assert_allclose(x[ACTION].numpy(), e["action"][:CHUNK], atol=1e-6)
            for src, key in CAMS.items():
                recovered = (x[key].permute(1, 2, 0).numpy() * 255).round().astype("uint8")
                np.testing.assert_array_equal(recovered, e[src][0])
            tail = ds[(i + 1) * T - 1]
            require(
                tail["action_is_pad"].tolist() == [False] + [True] * (CHUNK - 1), "动作窗口越过了轨迹边界"
            )
            del e
        print(f"{name} 回读通过，状态和动作、图像、文本、时间窗口均已抽查", flush=True)


def prepare(args):
    raw, root = args.raw, args.data
    manifest = scan(raw, args.expected_seeds)
    if args.command == "check":
        for ids in manifest["splits"].values():
            for seed in ids:
                for c in COLORS:
                    read_episode(path_for(raw, manifest, seed, c), seed, c)
        print("全部 NPZ 检查通过")
        return
    v = importlib.metadata.version("lerobot")
    require(v.split("+")[0] == "0.4.4", f"该脚本适配 LeRobot 0.4.4，当前安装为 {v}")
    if root.exists():
        m = root / "manifest.json"
        require(
            m.is_file() and json.loads(m.read_text()) == manifest,
            f"已有目录 {root} 与当前数据不匹配，保留原文件。请用 --data 指定新的目录",
        )
        print("复用已转换数据")
        verify(raw, root, manifest)
    else:
        require(args.command != "resume", "恢复训练时请提供原转换目录")
        root.parent.mkdir(parents=True, exist_ok=True)
        with tempfile.TemporaryDirectory(dir=root.parent, prefix="panda_build_") as tmp:
            building = Path(tmp)
            for name in manifest["splits"]:
                convert_split(raw, building, manifest, name)
            verify(raw, building, manifest)
            dump(building / "manifest.json", manifest)
            building.rename(root)
    return manifest


def build(args, train, source):
    from lerobot.configs.default import DatasetConfig
    from lerobot.configs.policies import PreTrainedConfig
    from lerobot.configs.train import TrainPipelineConfig
    from lerobot.datasets.utils import dataset_to_policy_features
    from lerobot.optim.factory import make_optimizer_and_scheduler
    from lerobot.policies.smolvla.modeling_smolvla import SmolVLAPolicy
    from lerobot.policies.smolvla.processor_smolvla import make_smolvla_pre_post_processors

    pc = PreTrainedConfig.from_pretrained(str(source))
    require(
        pc.type == "smolvla" and pc.max_state_dim >= DIM and pc.max_action_dim >= DIM,
        "基础模型不是兼容的 SmolVLA",
    )
    pc.device = args.device
    pc.pretrained_path = Path(source)
    pc.push_to_hub = False
    pc.vlm_model_name = args.vlm
    pc.chunk_size = CHUNK
    pc.n_action_steps = CHUNK
    pc.empty_cameras = 0
    pc.adapt_to_pi_aloha = False
    pc.freeze_vision_encoder = pc.train_expert_only = pc.train_state_proj = True
    pc.optimizer_lr = args.lr
    pc.scheduler_warmup_steps = min(250, args.steps // 10)
    pc.scheduler_decay_steps = args.steps
    # 使用 Panda 数据集的特征表替换基础权重配置中的 6 维状态、动作及三相机。
    ft = dataset_to_policy_features(train.meta.features)
    pc.input_features = {key: ft[key] for key in (STATE, *CAMS.values())}
    pc.output_features = {ACTION: ft[ACTION]}
    require(
        tuple(ft[STATE].shape) == tuple(ft[ACTION].shape) == (DIM,)
        and all(tuple(ft[key].shape) == (3, 256, 256) for key in CAMS.values()),
        "策略输入输出形状异常",
    )
    cfg = TrainPipelineConfig(
        dataset=DatasetConfig(repo_id=train.repo_id, root=str(train.root), use_imagenet_stats=False),
        policy=pc,
        output_dir=args.out,
        job_name="panda_red_blue",
        seed=args.seed,
        num_workers=args.workers,
        batch_size=args.batch_size,
        steps=args.steps,
        log_freq=20,
        save_freq=args.save_every,
        eval_freq=0,
        optimizer=pc.get_optimizer_preset(),
        scheduler=pc.get_scheduler_preset(),
    )
    policy = SmolVLAPolicy.from_pretrained(str(source), config=pc, strict=True)
    # 基础模型自带的归一化统计量属于其他机械臂。新处理器仅使用训练集。
    pre, post = make_smolvla_pre_post_processors(pc, dataset_stats=train.meta.stats)
    opt, sched = make_optimizer_and_scheduler(cfg, policy)
    print(f"已加载 {source}，可训练参数 {sum(p.numel() for p in policy.parameters() if p.requires_grad):,}")
    return cfg, policy, pre, post, opt, sched


def flow_loss(policy, pre, batch):
    x = pre(batch)
    mask = x["action_is_pad"]
    require(mask.shape == x[ACTION].shape[:2] and x[ACTION].shape[1:] == (CHUNK, DIM), "动作或掩码形状错误")
    # v0.4.4 的数据集输出 action_is_pad，SmolVLAPolicy.forward 读取 actions_id_pad。
    # 同时保留两个键，不修改本地安装的 LeRobot。
    x["actions_id_pad"] = mask
    loss, diag = policy.forward(x)
    require("losses_after_in_ep_bound" in diag, "当前 LeRobot 未使用轨迹边界掩码")
    return loss / (~mask).float().mean().clamp_min(1.0 / CHUNK)


def batches(train, args, start):
    import torch
    from torch.utils.data import DataLoader

    # 每个 epoch 独立生成排列。中断后按已完成的步数定位批次，避免每次重新从头采样。
    bs = args.batch_size
    size = len(train) // bs
    require(size > 0, "batch 过大")
    epoch, offset = divmod(start, size)
    while True:
        g = torch.Generator().manual_seed(args.seed + epoch)
        order = torch.randperm(len(train), generator=g).tolist()[offset * bs : size * bs]
        yield from DataLoader(
            train,
            batch_size=bs,
            sampler=order,
            num_workers=args.workers,
            pin_memory=args.device == "cuda",
            generator=g,
        )
        epoch += 1
        offset = 0


def validation(policy, pre, val, args):
    import torch
    from lerobot.utils.random_utils import seeded_context
    from torch.utils.data import DataLoader, Subset

    # 固定抽样位置与噪声，红蓝各占一半。每个窗口均不越界。
    indices = [e * T + t for e in range(val.num_episodes) for t in (0, 30, 60, 90, T - CHUNK)]
    loader = DataLoader(Subset(val, indices), batch_size=args.batch_size, num_workers=0)
    policy.eval()
    total = 0.0
    with torch.no_grad(), seeded_context(710):
        for b in loader:
            total += flow_loss(policy, pre, b).item() * len(b[STATE])
    result = total / len(indices)
    require(math.isfinite(result), "验证损失非有限")
    return result


def log(out, **row):
    line = json.dumps(row, ensure_ascii=False, allow_nan=False)
    with (out / "metrics.jsonl").open("a", encoding="utf-8") as f:
        f.write(line + "\n")
    print(line, flush=True)


def point_to(link, target):
    tmp = link.with_name("." + link.name + "-" + str(os.getpid()))
    tmp.symlink_to(target.name, target_is_directory=True)
    tmp.replace(link)


def fit(args):
    import torch
    from lerobot.utils.random_utils import set_seed
    from lerobot.utils.train_utils import get_step_checkpoint_dir, load_training_state, save_checkpoint

    out = args.out
    resume = args.command == "resume"
    last = out / "checkpoints" / "last"
    best = out / "checkpoints" / "best"
    spec = {
        "dataset": digest(args.data / "manifest.json"),
        "seed": args.seed,
        "steps": args.steps,
        "lr": args.lr,
        "batch_size": args.batch_size,
        "base": args.base,
        "vlm": args.vlm,
        "chunk": CHUNK,
    }
    if resume:
        require(last.is_dir() and (out / "run.json").is_file(), "没有可恢复的检查点，请检查 --out")
        require(
            json.loads((out / "run.json").read_text()) == spec, "数据或超参数与上次不一致，请核对 run.json"
        )
    else:
        require(not out.exists(), f"输出目录已存在 {out}，请用 resume 或选择新的 --out")
    set_seed(args.seed)
    torch.backends.cuda.matmul.allow_tf32 = True
    train, val = (open_split(args.data, split) for split in ("train", "val"))
    source = last.resolve() / "pretrained_model" if resume else args.base
    cfg, policy, pre, post, opt, sched = build(args, train, source)
    start = 0
    best_loss = float("inf")
    if resume:
        start, opt, sched = load_training_state(last.resolve(), opt, sched)
        if best.is_dir():
            best_loss = json.loads((best / "validation.json").read_text())["val_loss"]
        print(f"已恢复到第 {start} 步")
        if start >= args.steps:
            print("该训练已完成")
            return
    else:
        out.mkdir(parents=True, exist_ok=False)
        dump(out / "run.json", spec)
        shutil.copyfile(args.data / "manifest.json", out / "manifest.json")
    it = batches(train, args, start)
    running, n = 0.0, 0
    t0 = time.monotonic()
    params = [p for p in policy.parameters() if p.requires_grad]
    for step in range(start + 1, args.steps + 1):
        policy.train()
        batch = next(it)
        opt.zero_grad(set_to_none=True)
        loss = flow_loss(policy, pre, batch)
        require(torch.isfinite(loss).item(), f"第 {step} 步损失非有限")
        loss.backward()
        grad = torch.nn.utils.clip_grad_norm_(params, cfg.optimizer.grad_clip_norm, error_if_nonfinite=True)
        lr = opt.param_groups[0]["lr"]
        opt.step()
        sched.step()
        running += loss.item()
        n += 1
        if step == start + 1 or step % 20 == 0 or step == args.steps:
            log(
                out,
                step=step,
                train_loss=running / n,
                grad_norm=grad.item(),
                lr=lr,
                steps_per_s=round((step - start) / (time.monotonic() - t0), 3),
            )
            running, n = 0.0, 0
        if step == 100 or step % args.save_every == 0 or step == args.steps:
            score = validation(policy, pre, val, args)
            target = get_step_checkpoint_dir(out, args.steps, step)
            target.parent.mkdir(parents=True, exist_ok=True)
            with tempfile.TemporaryDirectory(dir=target.parent, prefix=".saving-") as temp:
                work = Path(temp)
                save_checkpoint(work, step, cfg, policy, opt, sched, pre, post)
                dump(work / "validation.json", {"step": step, "val_loss": score})
                work.rename(target)
            if score < best_loss:
                best_loss = score
                point_to(best, target)
            point_to(last, target)
            log(out, step=step, val_loss=score, best_val_loss=best_loss, checkpoint=target.name)
    print("训练结束，验证损失最低的权重目录", best / "pretrained_model", flush=True)


def upload(args):
    """在虚拟机上执行。单次 SSH 连接发送压缩数据流，远端校验通过后再就位。"""
    import gzip
    import io
    import subprocess
    import tarfile

    require(shutil.which("ssh"), "虚拟机需要 OpenSSH 客户端")
    raw = args.raw
    manifest = scan(raw, args.expected_seeds)
    script = Path(__file__).resolve()
    records = [(script, "panda_smolvla.py", digest(script))]
    for rel, checksum in manifest["files"].values():
        file = raw / rel
        require(file.resolve().is_relative_to(raw), f"文件指向数据目录之外 {file}")
        records.append((file, "datasets/raw_dataset/" + rel, checksum))
    server = input("请输入训练服务器的 SSH 用户名@地址，或本机已配置的 SSH 别名\n").strip()
    require(
        re.fullmatch(r"[A-Za-z0-9_][A-Za-z0-9_.@-]*", server), "请输入 SSH 地址，不要加入密码或命令行选项"
    )
    port = input("SSH 端口（回车沿用 SSH 配置）\n").strip()
    require(not port or (port.isdigit() and 1 <= int(port) <= 65535), "端口号无效")
    print(f"开始向 {server} 的 ~/vla_project 传输脚本和 {len(records) - 1} 条轨迹", flush=True)
    # 只在新建的临时目录解包。旧的原始数据和脚本如有不同，保留并报错。
    remote = """
set -eu
umask 077
mkdir -p "$HOME/vla_project/datasets"
cd "$HOME/vla_project"
work=$(mktemp -d "$PWD/.panda-upload.XXXXXXXX")
trap 'rm -rf -- "$work"' EXIT
tar -xzf - -C "$work"
(cd "$work" && sha256sum --quiet -c CHECKSUMS)
if [ -e panda_smolvla.py ] && ! cmp -s "$work/panda_smolvla.py" panda_smolvla.py; then
    echo "服务器有不同版本的 panda_smolvla.py，已保留旧文件" >&2
    exit 1
fi
if [ -e datasets/raw_dataset ]; then
    grep '  datasets/raw_dataset/' "$work/CHECKSUMS" | sha256sum --quiet -c - || {
        echo "服务器现有 raw_dataset 内容不同，已保留原目录" >&2
        exit 1
    }
else
    mv -Tn "$work/datasets/raw_dataset" datasets/raw_dataset
fi
mv -Tn "$work/panda_smolvla.py" panda_smolvla.py
sha256sum --quiet -c "$work/CHECKSUMS"
"""
    cmd = ["ssh", "-T"] + (["-p", port] if port else []) + [server, remote]
    checks = "".join(f"{h}  {name}\n" for _, name, h in records).encode()
    with subprocess.Popen(cmd, stdin=subprocess.PIPE) as proc:
        try:
            with (
                gzip.GzipFile(fileobj=proc.stdin, mode="wb", compresslevel=1) as stream,
                tarfile.open(fileobj=stream, mode="w|", dereference=True) as tar,
            ):
                for i, (path, name, _) in enumerate(records):
                    tar.add(path, arcname=name, recursive=False)
                    if i and i % 10 == 0:
                        print(f"已发送 {i}/{len(records) - 1} 条", flush=True)
                info = tarfile.TarInfo("CHECKSUMS")
                info.size = len(checks)
                tar.addfile(info, io.BytesIO(checks))
        finally:
            proc.stdin.close()
        require(proc.wait() == 0, "SSH 传输或校验失败，请检查以上信息")
    print("服务器端 SHA-256 校验通过。请在服务器的 ~/vla_project 中使用 run 开始微调。")


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("command", choices=["upload", "check", "prepare", "run", "resume"])
    p.add_argument("--raw", type=Path, help="原始数据目录，可直接指定 raw_dataset 的完整路径")
    p.add_argument("--data", type=Path, default=Path("datasets/panda_lerobot_v3"))
    p.add_argument("--out", type=Path, default=Path("outputs/panda_smolvla"))
    p.add_argument("--base", default=BASE, help="SmolVLA 仓库 ID 或本地预训练目录")
    p.add_argument("--vlm", default=VLM, help="SmolVLM2 仓库 ID 或本地目录，含 tokenizer")
    p.add_argument("--expected-seeds", type=int, default=80)
    p.add_argument("--steps", type=int, default=5000, help="总更新步数，默认 5000")
    p.add_argument("--save-every", type=int, default=1000)
    p.add_argument("--batch-size", type=int, default=4, help="默认 4，显存不足可改为 2")
    p.add_argument("--workers", type=int, default=0, help="数据加载进程数，默认 0，服务器可尝试 2")
    p.add_argument("--lr", type=float, default=1e-4)
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--device", choices=["cpu", "cuda"], default="cuda", help="默认 cuda，cpu 仅建议用于调试")
    args = p.parse_args()
    if args.raw is None:
        if args.command == "upload":
            args.raw = (
                Path.home() / "d2lros2/projects/openhutb_ros2/src/manipulation/pi0_mujoco_grasp/raw_dataset"
            )
        else:
            args.raw = Path("datasets/raw_dataset")
    os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")
    for k in ("raw", "data", "out"):
        setattr(args, k, getattr(args, k).expanduser().resolve())
    for k in ("base", "vlm"):
        loc = Path(getattr(args, k)).expanduser()
        if loc.is_dir():
            setattr(args, k, str(loc.resolve()))
    require(
        min(args.steps, args.batch_size, args.save_every, args.lr) > 0 and args.workers >= 0, "超参数异常"
    )
    if args.command == "upload":
        return upload(args)
    training = args.command in ("run", "resume")
    if training and args.device == "cuda":
        import torch

        require(torch.cuda.is_available(), "未检测到 CUDA，请核对 conda 环境和分配的 GPU")
        require(torch.cuda.device_count() == 1, "请通过 CUDA_VISIBLE_DEVICES 只暴露一张分配给你的 GPU")
        print("使用单卡", torch.cuda.get_device_name(0), flush=True)
    if args.command == "run":
        require(not args.out.exists(), f"{args.out} 已存在。若中断请用 resume，另开实验请改 --out")
    prepare(args)
    if training:
        fit(args)


if __name__ == "__main__":
    main()
