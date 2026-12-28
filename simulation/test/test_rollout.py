import unittest
import numpy as np

from pi0_mujoco_grasp.environment import PandaGraspEnv
from pi0_mujoco_grasp.expert_policy import ExpertPolicy
from pi0_mujoco_grasp.pi0_policy_stub import PLATE_XY


class TestRollout(unittest.TestCase):

    def setUp(self):
        self.env = PandaGraspEnv()
        self.policy = ExpertPolicy()
        self.addCleanup(self.env.close)

    def rollout(self, seed):
        """执行一次完整的专家抓取任务"""

        # 1. 初始化随机场景
        self.env.reset(randomize=True, seed=seed)

        cube_start = self.env.cube_pos().copy()

        # 2. 专家轨迹规划
        self.policy.plan(self.env)
        self.policy.build_trajectory()

        # 3. 获取仿真初始时间
        start_time = self.env.data.time

        # 4. 计算控制周期数量
        total_steps = round(
            self.policy.total_duration
            * self.env.control_hz
        )

        # 5. 执行完整专家轨迹
        for _ in range(total_steps):

            t = self.env.data.time - start_time

            action = self.policy.get_action(t)

            self.env.apply_action(action)

        # 6. 判断任务是否成功
        cube_final = self.env.cube_pos().copy()

        distance_xy = np.linalg.norm(
            cube_final[:2] - PLATE_XY
        )

        success = self.env.check_success()

        print(f"\nSeed: {seed}")
        print("方块初始位置:", cube_start)
        print("方块最终位置:", cube_final)
        print(f"距离圆盘中心: {distance_xy:.6f} m")
        print(f"控制次数: {total_steps}")
        print(f"仿真时间: {self.env.data.time:.4f} s")
        print(f"任务成功: {success}")

        return success

    def test_single_rollout(self):
        """测试1：单次完整抓取任务"""

        success = self.rollout(seed=42)

        self.assertTrue(success)

    def test_multiple_rollouts(self):
        """测试2：多个随机场景下的抓取成功率"""

        success_count = 0
        num_episodes = 10

        for seed in range(num_episodes):

            if self.rollout(seed):
                success_count += 1

        success_rate = success_count / num_episodes

        print("\n========== 综合测试结果 ==========")
        print(f"测试次数: {num_episodes}")
        print(f"成功次数: {success_count}")
        print(f"成功率: {success_rate:.2%}")

        # 初步验收阈值
        self.assertGreaterEqual(success_rate, 0.9)


if __name__ == "__main__":
    unittest.main(verbosity=2)