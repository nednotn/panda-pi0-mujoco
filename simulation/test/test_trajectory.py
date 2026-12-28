import unittest
import numpy as np

from pi0_mujoco_grasp.environment import PandaGraspEnv
from pi0_mujoco_grasp.expert_policy import ExpertPolicy


class TestTrajectory(unittest.TestCase):

    def setUp(self):
        self.env = PandaGraspEnv()
        self.policy = ExpertPolicy()

        self.env.reset(randomize=True, seed=42)
        self.policy.plan(self.env)
        self.policy.build_trajectory()

    def test_build_trajectory(self):
        """测试1：分段轨迹构建"""

        segments = self.policy.segments

        self.assertEqual(len(segments), 9)

        self.assertAlmostEqual(
            self.policy.total_duration, 11.2
        )

        previous_end = 0.0

        for seg in segments:

            # 检查时间连续性
            self.assertAlmostEqual(
                seg["start_time"], previous_end
            )

            self.assertGreater(
                seg["end_time"], seg["start_time"]
            )

            # 检查关节向量维度
            self.assertEqual(seg["q0"].shape, (7,))
            self.assertEqual(seg["q1"].shape, (7,))

            # 检查夹爪控制量范围
            self.assertTrue(0 <= seg["g0"] <= 1)
            self.assertTrue(0 <= seg["g1"] <= 1)

            previous_end = seg["end_time"]

    def test_action_format(self):
        """测试2：动作数据格式"""

        times = np.linspace(
            0, self.policy.total_duration, 100
        )

        for t in times:
            action = self.policy.get_action(t)

            self.assertEqual(action.shape, (8,))
            self.assertEqual(action.dtype, np.float32)
            self.assertTrue(np.all(np.isfinite(action)))
            self.assertTrue(0 <= action[7] <= 1)

    def test_interpolation(self):
        """测试3：Smoothstep插值正确性"""

        seg = self.policy.segments[0]

        # 检查多个归一化时间点
        for u in [0.0, 0.25, 0.5, 0.75, 1.0]:

            t = seg["start_time"] + u * (
                seg["end_time"] - seg["start_time"]
            )

            s = 3 * u**2 - 2 * u**3

            expected_q = (
                seg["q0"] * (1 - s)
                + seg["q1"] * s
            )

            actual_q = self.policy.get_action(t)[:7]

            np.testing.assert_allclose(
                actual_q, expected_q,
                atol=1e-6, rtol=0
            )

    def test_gripper(self):
        """测试4：夹爪控制量正确性"""

        expected_values = [
            (0.0, 1.0),
            (3.0, 1.0),
            (3.4, 0.5),
            (3.8, 0.0),
            (5.0, 0.0),
            (8.4, 0.0),
            (8.8, 0.5),
            (9.2, 1.0),
            (11.2, 1.0)
        ]

        for t, expected_g in expected_values:

            action = self.policy.get_action(t)

            self.assertAlmostEqual(
                float(action[7]),
                expected_g,
                places=6
            )

    def test_time_boundary(self):
        """测试5：时间边界及越界处理"""

        duration = self.policy.total_duration

        first_action = self.policy.get_action(0.0)
        last_action = self.policy.get_action(duration)

        # 负数时间应返回初始动作
        np.testing.assert_array_equal(
            self.policy.get_action(-1.0),
            first_action
        )

        # 超出总时长应返回最终动作
        np.testing.assert_array_equal(
            self.policy.get_action(duration + 1.0),
            last_action
        )

        # 检查各运动区间边界
        for seg in self.policy.segments:

            action = self.policy.get_action(
                seg["end_time"]
            )

            np.testing.assert_allclose(
                action[:7], seg["q1"],
                atol=1e-6, rtol=0
            )

            self.assertAlmostEqual(
                float(action[7]), seg["g1"],
                places=6
            )

    def test_is_done(self):
        """测试6：轨迹结束条件"""

        duration = self.policy.total_duration

        self.assertFalse(self.policy.is_done(0.0))

        self.assertFalse(
            self.policy.is_done(duration - 0.01)
        )

        self.assertTrue(
            self.policy.is_done(duration)
        )

        self.assertTrue(
            self.policy.is_done(duration + 0.01)
        )

    def test_rebuild_trajectory(self):
        """测试7：重复构建轨迹"""

        old_action = self.policy.get_action(1.8).copy()

        # 使用不同随机种子重新规划
        self.env.reset(randomize=True, seed=100)
        self.policy.plan(self.env)
        self.policy.build_trajectory()

        self.assertEqual(len(self.policy.segments), 9)

        self.assertAlmostEqual(
            self.policy.total_duration, 11.2
        )

        new_action = self.policy.get_action(1.8)

        # 新轨迹应对应新的方块位置
        self.assertFalse(
            np.allclose(old_action[:7], new_action[:7])
        )

    def test_environment_state(self):
        """测试8：动作生成不改变仿真状态"""

        qpos_before = self.env.data.qpos.copy()
        qvel_before = self.env.data.qvel.copy()
        ctrl_before = self.env.data.ctrl.copy()
        time_before = self.env.data.time

        self.policy.build_trajectory()

        for t in np.linspace(
            0, self.policy.total_duration, 168
        ):
            self.policy.get_action(t)

        np.testing.assert_array_equal(
            qpos_before, self.env.data.qpos
        )

        np.testing.assert_array_equal(
            qvel_before, self.env.data.qvel
        )

        np.testing.assert_array_equal(
            ctrl_before, self.env.data.ctrl
        )

        self.assertEqual(
            time_before, self.env.data.time
        )


if __name__ == "__main__":
    unittest.main(verbosity=2)