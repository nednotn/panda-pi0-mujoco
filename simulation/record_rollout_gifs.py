from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw

from pi0_mujoco_grasp.environment import PandaGraspEnv
from pi0_mujoco_grasp.expert_policy import ExpertPolicy


TASKS = {
    "red": "Pick up the red cube and place it on the plate.",
    "blue": "Pick up the blue cube and place it on the plate."
}


def make_frame(images, seed, target_color, t):
    """拼接双相机画面，并添加任务信息"""

    front = images["front"]
    wrist = images["wrist"]

    # 横向拼接双相机图像
    combined = np.concatenate([front, wrist], axis=1)

    image = Image.fromarray(combined)

    # 在图像上方增加信息区域
    canvas = Image.new(
        "RGB",
        (image.width, image.height + 45),
        color=(25, 25, 25)
    )

    canvas.paste(image, (0, 45))

    draw = ImageDraw.Draw(canvas)

    color = (255, 80, 80) if target_color == "red" else (80, 140, 255)

    draw.text(
        (8, 5),
        f"Seed: {seed} | Target: {target_color.upper()} | Time: {t:.2f}s",
        fill=color
    )

    draw.text((8, 26), "Front Camera", fill="white")

    draw.text(
        (front.shape[1] + 8, 26),
        "Wrist Camera",
        fill="white"
    )

    return canvas


def collect_frames(env, policy, seed, target_color):
    """执行指定颜色方块的抓取任务"""

    # 1. 初始化场景
    env.reset(randomize=True, seed=seed)

    red_start = env.cube_pos("red").copy()
    blue_start = env.cube_pos("blue").copy()

    # 2. 根据目标颜色规划专家轨迹
    policy.plan(env, target_color=target_color)
    policy.build_trajectory()

    frames = []

    start_time = env.data.time

    total_steps = round(
        policy.total_duration * env.control_hz
    )

    # 3. 执行完整抓取任务
    for _ in range(total_steps):

        t = env.data.time - start_time

        images = env.get_camera_images()

        frame = make_frame(
            images, seed, target_color, t
        )

        frames.append(frame)

        action = policy.get_action(t)

        env.apply_action(action)

    # 4. 获取最终状态
    red_final = env.cube_pos("red").copy()
    blue_final = env.cube_pos("blue").copy()

    success = env.check_success(
        target_color=target_color
    )

    # 5. 额外保存任务结束时的画面
    final_frame = make_frame(
        env.get_camera_images(),
        seed,
        target_color,
        env.data.time - start_time
    )

    draw = ImageDraw.Draw(final_frame)

    draw.text(
        (8, 65),
        f"Success: {success}",
        fill=(0, 255, 0) if success else (255, 0, 0),
        stroke_width=1,
        stroke_fill="black"
    )

    frames.append(final_frame)

    # 6. 保存本次任务信息
    info = {
        "seed": seed,
        "target_color": target_color,
        "task": TASKS[target_color],
        "red_start": red_start,
        "blue_start": blue_start,
        "red_final": red_final,
        "blue_final": blue_final,
        "success": success,
        "sim_time": env.data.time - start_time
    }

    return frames, info


def save_gif(frames, save_path, fps=15):
    """将图像序列保存为GIF"""

    # GIF的时间精度为10ms，使用累计时间进行取整
    boundaries = [
        round(i * 100 / fps) * 10
        for i in range(len(frames))
    ]

    durations = [
        boundaries[i + 1] - boundaries[i]
        for i in range(len(boundaries) - 1)
    ]

    # 最后一帧停留700ms，方便观察任务结果
    durations.append(700)

    frames[0].save(
        save_path,
        save_all=True,
        append_images=frames[1:],
        duration=durations,
        loop=0
    )


def print_result(info):
    """输出任务执行结果"""

    print("=" * 60)
    print(f"Seed: {info['seed']}")
    print(f"Task: {info['task']}")
    print(f"红色方块初始位置: {info['red_start']}")
    print(f"蓝色方块初始位置: {info['blue_start']}")
    print(f"红色方块最终位置: {info['red_final']}")
    print(f"蓝色方块最终位置: {info['blue_final']}")
    print(f"任务成功: {info['success']}")
    print(f"仿真时间: {info['sim_time']:.4f}s")

    # 检查非目标方块的位移
    other_color = (
        "blue" if info["target_color"] == "red" else "red"
    )

    displacement = np.linalg.norm(
        info[f"{other_color}_final"]
        - info[f"{other_color}_start"]
    )

    print(f"非目标方块位移: {displacement:.6f}m")


def main():

    output_dir = Path("gifs")
    output_dir.mkdir(exist_ok=True)

    env = PandaGraspEnv()
    policy = ExpertPolicy()

    # 初次测试只使用一个seed
    seeds = [0,1,2,42]

    success_count = 0
    total_count = 0

    try:
        for seed in seeds:

            results = {}

            # 相同初始场景，分别执行红蓝抓取任务
            for target_color in ["red", "blue"]:

                frames, info = collect_frames(
                    env,
                    policy,
                    seed,
                    target_color
                )

                save_path = (
                    output_dir
                    / f"seed_{seed}_{target_color}.gif"
                )

                save_gif(
                    frames,
                    save_path,
                    fps=env.control_hz
                )

                print_result(info)
                print(f"GIF保存路径: {save_path}")

                results[target_color] = info

                success_count += int(bool(info["success"]))
                total_count += 1

                del frames

            # 验证两个任务使用相同的初始场景
            for color in ["red", "blue"]:

                np.testing.assert_array_equal(
                    results["red"][f"{color}_start"],
                    results["blue"][f"{color}_start"]
                )

            print(f"\nSeed {seed}: 初始场景一致性验证通过")

        print("\n========== 最终测试结果 ==========")
        print(f"任务总数: {total_count}")
        print(f"成功次数: {success_count}")
        print(f"成功率: {success_count / total_count:.2%}")

    finally:
        env.close()


if __name__ == "__main__":
    main()


'''
export MUJOCO_GL=glfw
export LIBGL_ALWAYS_SOFTWARE=1

python3 record_rollout_gifs.py
'''