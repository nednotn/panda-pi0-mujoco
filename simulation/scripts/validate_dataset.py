from pathlib import Path

import numpy as np


ROOT = Path("raw_dataset")

EXPECTED_SEEDS = 80
EXPECTED_FRAMES = 168
EXPECTED_FPS = 15
PHYSICS_TIMESTEP = 0.002

TASKS = {
    "red": "Pick up the red cube and place it on the plate.",
    "blue": "Pick up the blue cube and place it on the plate."
}

# 需要检查的数据字段、形状和类型
FEATURES = {
    "front": ((168, 256, 256, 3), np.uint8),
    "wrist": ((168, 256, 256, 3), np.uint8),
    "state": ((168, 8), np.float32),
    "action": ((168, 8), np.float32),
    "timestamps": ((168,), np.float64),
    "sim_times": ((168,), np.float64),
    "task": ((), np.str_),
    "target_color": ((), np.str_),
    "seed": ((), np.int64),
    "fps": ((), np.int64),
    "success": ((), np.bool_)
}


def require(condition, message):
    """检查条件，不满足时抛出异常。"""
    if not condition:
        raise ValueError(message)


def validate_episode(file_path, expected_seed, color):
    """验证单条 Episode。"""

    with np.load(file_path, allow_pickle=False) as data:

        # 1. 检查字段是否完整
        require(
            set(data.files) == set(FEATURES),
            f"字段不匹配: {data.files}"
        )

        # 完整读取全部字段，同时检查归档文件可读性
        arrays = {key: data[key] for key in FEATURES}

        # 2. 检查 Shape 和 Dtype
        for key, (shape, dtype) in FEATURES.items():
            arr = arrays[key]

            require(
                arr.shape == shape,
                f"{key} shape错误: {arr.shape}"
            )

            require(
                np.issubdtype(arr.dtype, dtype),
                f"{key} dtype错误: {arr.dtype}"
            )

        # 3. 检查数值合法性
        for key in [
            "state", "action", "timestamps", "sim_times"
        ]:
            require(
                np.isfinite(arrays[key]).all(),
                f"{key} 存在NaN或Inf"
            )

        # 检查夹爪状态和动作范围
        for key in ["state", "action"]:
            gripper = arrays[key][:, 7]

            require(
                np.all(gripper >= -1e-6)
                and np.all(gripper <= 1.0 + 1e-6),
                f"{key} 夹爪数值超出[0, 1]"
            )

        # 4. 检查任务元数据
        require(
            arrays["seed"].item() == expected_seed,
            "Seed不匹配"
        )

        require(
            arrays["fps"].item() == EXPECTED_FPS,
            "FPS错误"
        )

        require(
            arrays["success"].item(),
            "任务执行失败"
        )

        require(
            arrays["target_color"].item() == color,
            "目标颜色不匹配"
        )

        require(
            arrays["task"].item() == TASKS[color],
            "语言指令不匹配"
        )

        # 5. 检查标准采样时间戳
        timestamps = arrays["timestamps"]

        expected_timestamps = (
            np.arange(EXPECTED_FRAMES) / EXPECTED_FPS
        )

        require(
            np.allclose(
                timestamps,
                expected_timestamps,
                atol=1e-6,
                rtol=0
            ),
            "标准采样时间戳错误"
        )

        # 6. 检查实际物理仿真时间
        sim_dt = np.diff(arrays["sim_times"])

        require(
            np.all(sim_dt > 0),
            "物理仿真时间不是严格递增的"
        )

        require(
            np.allclose(
                sim_dt,
                1.0 / EXPECTED_FPS,
                atol=PHYSICS_TIMESTEP + 1e-6,
                rtol=0
            ),
            "物理仿真时间间隔异常"
        )

        # 仅保留配对检查所需的数据，减少内存占用
        return {
            "front_initial": arrays["front"][0].copy(),
            "wrist_initial": arrays["wrist"][0].copy(),
            "state_initial": arrays["state"][0].copy(),
            "action": arrays["action"].copy()
        }


def validate_pair(red, blue):
    """检查相同Seed下的红蓝任务配对关系。"""

    warnings = []

    # 初始机器人状态应该一致
    require(
        np.allclose(
            red["state_initial"],
            blue["state_initial"],
            atol=1e-6,
            rtol=0
        ),
        "红蓝任务初始机器人状态不一致"
    )

    # 检查初始视觉观测
    for key in ["front_initial", "wrist_initial"]:

        if not np.array_equal(red[key], blue[key]):

            diff = np.abs(
                red[key].astype(np.float32)
                - blue[key].astype(np.float32)
            )

            warnings.append(
                f"{key} 图像不完全一致，"
                f"平均像素差={diff.mean():.6f}，"
                f"最大像素差={diff.max():.1f}"
            )

    # 不同语言任务应该产生不同的动作序列
    require(
        not np.allclose(
            red["action"],
            blue["action"],
            atol=1e-6,
            rtol=0
        ),
        "红蓝任务动作序列相同"
    )

    return warnings


def main():

    require(ROOT.is_dir(), f"数据集目录不存在: {ROOT}")

    seed_dirs = sorted(
        path for path in ROOT.glob("seed_*")
        if path.is_dir()
    )

    npz_files = list(ROOT.rglob("*.npz"))

    errors = []
    warnings = []

    valid_episodes = 0
    valid_pairs = 0

    print("=" * 60)
    print("Dataset Validation")
    print("=" * 60)

    print(f"Seed directories: {len(seed_dirs)}")
    print(f"NPZ files: {len(npz_files)}")

    if len(seed_dirs) != EXPECTED_SEEDS:
        errors.append("Seed目录数量错误")

    if len(npz_files) != EXPECTED_SEEDS * 2:
        errors.append("NPZ文件数量错误")

    for seed_dir in seed_dirs:

        try:
            seed = int(seed_dir.name.split("_")[-1])

            require(
                {p.name for p in seed_dir.glob("*.npz")}
                == {"red.npz", "blue.npz"},
                "Episode文件不完整或存在额外文件"
            )

            red = validate_episode(
                seed_dir / "red.npz", seed, "red"
            )
            valid_episodes += 1

            blue = validate_episode(
                seed_dir / "blue.npz", seed, "blue"
            )
            valid_episodes += 1

            pair_warnings = validate_pair(red, blue)

            for warning in pair_warnings:
                warnings.append(
                    f"{seed_dir.name}: {warning}"
                )

            valid_pairs += 1

            print(f"[PASS] {seed_dir.name}")

        except Exception as exc:
            message = f"{seed_dir.name}: {exc}"
            errors.append(message)
            print(f"[FAIL] {message}")

    print("\n" + "=" * 60)
    print("Validation Summary")
    print("=" * 60)

    print(f"Valid episodes : {valid_episodes}/{EXPECTED_SEEDS * 2}")
    print(f"Valid pairs    : {valid_pairs}/{EXPECTED_SEEDS}")
    print(f"Total frames   : {valid_episodes * EXPECTED_FRAMES}")
    print(f"Errors         : {len(errors)}")
    print(f"Warnings       : {len(warnings)}")

    for error in errors:
        print("[ERROR]", error)

    for warning in warnings:
        print("[WARNING]", warning)

    if errors:
        print("\nDATASET VALIDATION FAILED")
        return 1

    if warnings:
        print("\nDATASET VALIDATION PASSED WITH WARNINGS")
    else:
        print("\nDATASET VALIDATION PASSED")

    return 0


if __name__ == "__main__":
    raise SystemExit(main())