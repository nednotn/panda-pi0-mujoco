import time
from pathlib import Path
import numpy as np

from .environment import PandaGraspEnv
from .expert_policy import ExpertPolicy
from pathlib import Path
from tempfile import TemporaryDirectory
from zipfile import BadZipFile


TASKS = {
    "red": "Pick up the red cube and place it on the plate.",
    "blue": "Pick up the blue cube and place it on the plate."
}


def collect_episode(
    env: PandaGraspEnv,
    policy: ExpertPolicy,
    seed: int,
    target_color: str,
    swap_positions: bool = False
):
    """采集一条完整的专家示范轨迹"""

    # 1. 检查任务是否合法
    if target_color not in TASKS:
        raise ValueError(f"未知的目标颜色: {target_color}")

    task = TASKS[target_color]

    # 2. 记录实际采集开始时间
    wall_start = time.perf_counter()

    # 3. 初始化随机场景
    env.reset(randomize=True, seed=seed, swap_positions=swap_positions)

    # 4. 专家轨迹规划
    policy.plan(env, target_color=target_color)
    policy.build_trajectory()

    # 5. 初始化数据容器
    frames = []

    start_time = env.data.time

    total_steps = round(
        policy.total_duration * env.control_hz
    )

    # 6. 执行专家轨迹并采集数据
    for step_idx in range(total_steps):

        t = env.data.time - start_time

        # 获取当前观测
        observation = env.get_observation()

        # 获取当前专家动作
        action = policy.get_action(t)

        # 构建一帧训练数据
        frame = {
            "observation.state":
                observation["observation.state"].copy(),

            "observation.images.front":
                observation["observation.images.front"].copy(),

            "observation.images.wrist":
                observation["observation.images.wrist"].copy(),

            "action": action.copy(),

            "task": task,

            "timestamp": step_idx / env.control_hz,

            "sim_time": t
        }

        frames.append(frame)

        # 执行动作，推进仿真
        env.apply_action(action)

    # 7. 判断任务是否成功
    success = env.check_success(
        target_color=target_color
    )

    # 8. 计算实际采集耗时
    elapsed = time.perf_counter() - wall_start

    print("\n========== Episode 采集结果 ==========")
    print(f"Seed: {seed}")
    print(f"Task: {task}")
    print(f"采集帧数: {len(frames)}")
    print(f"任务成功: {success}")
    print(f"仿真时长: {env.data.time - start_time:.4f}s")
    print(f"实际采集耗时: {elapsed:.2f}s")

    # 9. 过滤失败轨迹
    if not success:
        frames.clear()

    return frames, success

def collect_paired_episodes(
    env: PandaGraspEnv,
    policy: ExpertPolicy,
    seed: int,
    swap_positions: bool = False
):
    """采集指定布局下的红蓝配对专家示范"""

    episodes = {}

    for target_color in ["red", "blue"]:

        frames, success = collect_episode(
            env=env,
            policy=policy,
            seed=seed,
            target_color=target_color,
            swap_positions=swap_positions
        )

        if not success:
            print(f"Seed {seed}: {target_color}任务失败")
            return {}, False

        episodes[target_color] = frames

    return episodes, True

def collect_four_episodes(
    env: PandaGraspEnv,
    policy: ExpertPolicy,
    seed: int
):
    """采集同一Seed下两种布局、四条专家示范轨迹"""

    # 1. 验证初始位置交换关系
    env.reset(
        randomize=True,
        seed=seed,
        swap_positions=False
    )

    red_normal = env.cube_pos("red").copy()
    blue_normal = env.cube_pos("blue").copy()

    env.reset(
        randomize=True,
        seed=seed,
        swap_positions=True
    )

    red_swapped = env.cube_pos("red").copy()
    blue_swapped = env.cube_pos("blue").copy()

    np.testing.assert_array_equal(
        red_normal, blue_swapped
    )

    np.testing.assert_array_equal(
        blue_normal, red_swapped
    )

    print("颜色位置交换关系验证通过")

    # 2. 分别采集两种布局
    all_episodes = {}

    for layout, swap_positions in [
        ("normal", False),
        ("swapped", True)
    ]:

        print(f"\n开始采集 Seed {seed}, Layout: {layout}")

        episodes, success = collect_paired_episodes(
            env=env,
            policy=policy,
            seed=seed,
            swap_positions=swap_positions
        )

        if not success:
            print(f"Seed {seed}: {layout}布局采集失败")
            return {}, False

        # 验证当前布局下红蓝轨迹的配对关系
        validate_paired_episodes(episodes)

        all_episodes[layout] = episodes

    return all_episodes, True

def validate_paired_episodes(episodes):
    """验证红蓝配对专家示范数据"""

    red_frames = episodes["red"]
    blue_frames = episodes["blue"]

    # 1. 检查轨迹长度
    assert len(red_frames) == len(blue_frames) == 168

    # 2. 检查初始机器人状态一致
    np.testing.assert_array_equal(
        red_frames[0]["observation.state"],
        blue_frames[0]["observation.state"]
    )

    # 3. 检查初始双相机图像一致
    for camera in ["front", "wrist"]:

        key = f"observation.images.{camera}"

        red_image = red_frames[0][key]
        blue_image = blue_frames[0][key]

        # 转换数据类型，避免uint8减法溢出
        diff = np.abs(
            red_image.astype(np.int16)
            - blue_image.astype(np.int16)
        )

        max_diff = diff.max()
        mean_diff = diff.mean()
        mismatch_ratio = np.count_nonzero(diff) / diff.size

        print(f"\nCamera: {camera}")
        print(f"最大绝对误差: {max_diff}")
        print(f"平均绝对误差: {mean_diff:.6f}")
        print(f"不一致元素比例: {mismatch_ratio:.2%}")

        # 检查最大绝对误差
        np.testing.assert_allclose(
            red_image.astype(np.float32),
            blue_image.astype(np.float32),
            atol=3.0,
            rtol=0
        )

        # 检查整体图像差异
        assert mean_diff <= 0.1, \
            f"{camera} 初始图像平均误差过大"

    # 4. 检查语言指令正确
    assert all(
        frame["task"] == TASKS["red"]
        for frame in red_frames
    )

    assert all(
        frame["task"] == TASKS["blue"]
        for frame in blue_frames
    )

    # 5. 获取完整专家动作序列
    red_actions = np.stack([
        frame["action"]
        for frame in red_frames
    ])

    blue_actions = np.stack([
        frame["action"]
        for frame in blue_frames
    ])

    # 6. 检查动作序列存在差异
    assert not np.allclose(
        red_actions,
        blue_actions
    ), "不同语言任务的动作序列不应该完全相同"

    # 7. 计算动作序列差异
    action_difference = np.linalg.norm(
        red_actions[:, :7] - blue_actions[:, :7],
        axis=1
    )

    print("\n========== 配对数据验证结果 ==========")
    print("轨迹长度一致: True")
    print("初始机器人状态一致: True")
    print("初始双相机图像一致: True")
    print("语言指令正确且不同: True")
    print("专家动作序列存在差异: True")
    print(f"平均关节向量差异: {action_difference.mean():.6f}")
    print(f"最大关节向量差异: {action_difference.max():.6f}")

    return True

def save_episode(
    frames,
    seed: int,
    target_color: str,
    fps: int,
    output_dir="raw_dataset",
    layout=None
):
    """将单条专家示范轨迹保存为npz文件"""

    if not frames:
        raise ValueError("不能保存空轨迹")

    if target_color not in TASKS:
        raise ValueError("未知的目标颜色")

    if not all(frame["task"] == TASKS[target_color]
               for frame in frames):
        raise ValueError("轨迹中的语言指令不一致")

    # 1. 将逐帧数据转换为完整的时序数组
    front = np.stack([
        frame["observation.images.front"]
        for frame in frames
    ])

    wrist = np.stack([
        frame["observation.images.wrist"]
        for frame in frames
    ])

    state = np.stack([
        frame["observation.state"]
        for frame in frames
    ])

    action = np.stack([
        frame["action"]
        for frame in frames
    ])

    timestamps = np.array([
        frame["timestamp"]
        for frame in frames
    ], dtype=np.float64)

    sim_times = np.array([
        frame["sim_time"]
        for frame in frames
    ], dtype=np.float64)

    # 2. 创建对应场景的保存目录
    save_dir = Path(output_dir) / f"seed_{seed:06d}"
    if layout is not None:
        save_dir = save_dir / layout

    save_dir.mkdir(parents=True, exist_ok=True)
    save_path = save_dir / f"{target_color}.npz"


    # 防止意外覆盖已有数据
    if save_path.exists():
        raise FileExistsError(save_path)

    # 3. 保存数据
    np.savez(
        save_path,
        front=front,
        wrist=wrist,
        state=state,
        action=action,
        timestamps=timestamps,
        sim_times=sim_times,
        task=TASKS[target_color],
        target_color=target_color,
        seed=np.int64(seed),
        fps=np.int64(fps),
        success=np.bool_(True)
    )

    # 4. 输出文件信息
    size_mb = save_path.stat().st_size / 1024**2

    print(f"保存路径: {save_path}")
    print(f"文件大小: {size_mb:.2f} MiB")

    return save_path

def load_episode(file_path):
    """从npz文件中读取单条专家示范轨迹"""

    with np.load(file_path, allow_pickle=False) as data:

        episode = {
            key: data[key]
            for key in data.files
        }

    return episode

def collect_batch(
    env: PandaGraspEnv,
    policy: ExpertPolicy,
    num_pairs: int = 80,
    start_seed: int = 0,
    end_seed: int = 999,
    output_dir: str = "raw_dataset"
):
    """批量采集指定数量的红蓝配对专家示范"""

    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    completed_seeds = set()

    attempted_count = 0
    failed_count = 0

    wall_start = time.perf_counter()

    # 检查已经保存的配对数据是否完整
    def check_saved_pair(pair_dir, seed):

        for color in ["red", "blue"]:

            file_path = pair_dir / f"{color}.npz"

            episode = load_episode(file_path)

            if (
                episode["seed"].item() != seed
                or episode["target_color"].item() != color
                or episode["task"].item() != TASKS[color]
                or not episode["success"].item()
                or episode["fps"].item() != env.control_hz
                or episode["state"].shape != (168, 8)
                or episode["action"].shape != (168, 8)
                or episode["front"].shape != (168, 256, 256, 3)
                or episode["wrist"].shape != (168, 256, 256, 3)
            ):
                raise ValueError(f"数据格式或元数据错误: {file_path}")

    # 打印当前采集进度
    def print_progress():

        count = len(completed_seeds)

        print("\n========== 当前采集进度 ==========")
        print(f"配对场景: {count}/{num_pairs}")
        print(f"红色 Episode: {count}/{num_pairs}")
        print(f"蓝色 Episode: {count}/{num_pairs}")
        print(f"总 Episode: {count * 2}/{num_pairs * 2}")
        print(f"完成比例: {count / num_pairs:.2%}", flush=True)

    # 1. 扫描已有数据，实现断点续采
    for seed in range(start_seed, end_seed + 1):

        pair_dir = output_dir / f"seed_{seed:06d}"

        if not pair_dir.exists():
            continue

        try:
            check_saved_pair(pair_dir, seed)
            completed_seeds.add(seed)

        except (OSError, ValueError, KeyError, EOFError, BadZipFile) as e:
            print(f"Seed {seed}: 已有数据不完整或无效，跳过: {e}")

    print(f"\n检测到已有有效配对数据: {len(completed_seeds)} 组")

    print_progress()

    # 2. 遍历不同随机种子
    for seed in range(start_seed, end_seed + 1):

        # 达到采集目标
        if len(completed_seeds) >= num_pairs:
            break

        pair_dir = output_dir / f"seed_{seed:06d}"

        # 跳过已存在的目录，避免覆盖数据
        if pair_dir.exists():
            continue

        attempted_count += 1

        print("\n" + "=" * 60)
        print(f"开始采集 Seed: {seed}", flush=True)

        # 3. 采集配对专家示范
        episodes, success = collect_paired_episodes(
            env=env,
            policy=policy,
            seed=seed
        )

        # 任意任务失败，放弃整组数据
        if not success:

            failed_count += 1

            print(f"Seed {seed}: 抓取任务失败，跳过")
            print_progress()

            continue

        # 4. 验证配对数据
        try:
            validate_paired_episodes(episodes)

        except AssertionError as e:

            failed_count += 1

            print(f"Seed {seed}: 配对验证失败: {e}")

            del episodes

            print_progress()

            continue

        # 5. 保存红蓝配对数据
        # 先写入临时目录，全部成功后再移动至正式目录
        with TemporaryDirectory(
            dir=output_dir,
            prefix=".collect_"
        ) as temp_dir:

            for color in ["red", "blue"]:

                save_episode(
                    frames=episodes[color],
                    seed=seed,
                    target_color=color,
                    fps=env.control_hz,
                    output_dir=temp_dir
                )

            temp_pair_dir = (
                Path(temp_dir) / f"seed_{seed:06d}"
            )

            # 检查保存后的文件
            check_saved_pair(temp_pair_dir, seed)

            # 两条数据均保存成功后，移动到正式目录
            temp_pair_dir.rename(pair_dir)

        # 6. 更新采集进度
        completed_seeds.add(seed)

        print(f"\nSeed {seed}: 配对数据采集成功")
        print(f"保存目录: {pair_dir}")

        # 释放当前配对数据占用的内存
        del episodes

        print_progress()

    # 7. 输出最终统计结果
    elapsed = time.perf_counter() - wall_start

    completed_count = len(completed_seeds)

    print("\n" + "=" * 60)
    print("========== 批量采集最终结果 ==========")

    print(f"成功配对数量: {completed_count}/{num_pairs}")
    print(f"红色 Episode: {completed_count}")
    print(f"蓝色 Episode: {completed_count}")
    print(f"总 Episode: {completed_count * 2}")
    print(f"本次尝试场景数: {attempted_count}")
    print(f"本次失败场景数: {failed_count}")

    if attempted_count > 0:
        success_rate = (
            (attempted_count - failed_count)
            / attempted_count
        )
        print(f"本次配对成功率: {success_rate:.2%}")

    print(f"本次运行总耗时: {elapsed / 60:.2f} min")

    if completed_count >= num_pairs:
        print("已达到目标采集数量")
    else:
        print("Seed 范围已耗尽，尚未达到目标采集数量")

    return sorted(completed_seeds)


from tempfile import TemporaryDirectory


def collect_color_swap_batch(
    env,
    policy,
    num_groups=4,
    start_seed=0,
    end_seed=100,
    output_dir="raw_dataset_color_swap"
):
    """批量采集颜色位置交换配对数据"""

    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    completed = 0

    for seed in range(start_seed, end_seed + 1):

        if completed >= num_groups:
            break

        pair_dir = output_dir / f"seed_{seed:06d}"

        if pair_dir.exists():
            raise FileExistsError(
                f"场景目录已经存在: {pair_dir}"
            )

        episodes, success = collect_four_episodes(
            env=env,
            policy=policy,
            seed=seed
        )

        if not success:
            print(f"Seed {seed}: 采集失败，跳过")
            continue

        # 使用临时目录，防止仅保存部分轨迹
        with TemporaryDirectory(dir=output_dir) as temp_dir:

            for layout in ["normal", "swapped"]:

                for color in ["red", "blue"]:

                    save_episode(
                        frames=episodes[layout][color],
                        seed=seed,
                        target_color=color,
                        fps=env.control_hz,
                        output_dir=temp_dir,
                        layout=layout
                    )

            temp_seed_dir = (
                Path(temp_dir) / f"seed_{seed:06d}"
            )

            temp_seed_dir.rename(pair_dir)

        completed += 1

        print("\n========== 采集进度 ==========")
        print(f"配对场景: {completed}/{num_groups}")
        print(f"红色任务: {completed * 2}/{num_groups * 2}")
        print(f"蓝色任务: {completed * 2}/{num_groups * 2}")
        print(f"总Episode: {completed * 4}/{num_groups * 4}")
        print(f"完成比例: {completed / num_groups:.2%}", flush=True)

        del episodes

    if completed < num_groups:
        raise RuntimeError("Seed范围耗尽，未达到目标采集数量")

    print("颜色位置交换数据集采集完成")


def main():
    env = PandaGraspEnv()
    policy = ExpertPolicy()

    try:
        collect_color_swap_batch(
            env=env,
            policy=policy,
            num_groups=80,
            start_seed=100,
            end_seed=200,
            output_dir="raw_dataset5"# 3是小样本3,4是100
        )

    finally:
        env.close()


if __name__ == "__main__":
    main()

'''
export MUJOCO_GL=glfw
export LIBGL_ALWAYS_SOFTWARE=1

python3 -m pi0_mujoco_grasp.collect_dataset2
'''