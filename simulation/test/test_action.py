import unittest
import numpy as np

from pi0_mujoco_grasp.environment import PandaGraspEnv
from pi0_mujoco_grasp.app import GRIP_OPEN, GRIP_CLOSE


class TestAction(unittest.TestCase):

    def setUp(self):
        self.env = PandaGraspEnv()
        self.addCleanup(self.env.close)
        self.env.reset(randomize=True, seed=42)

        self.action = self.env.get_robot_state()

    def test_invalid_shape(self):
        """测试1：非法动作维度"""

        for shape in [(7,), (9,), (1, 8), (8, 1)]:

            action = np.zeros(shape)

            with self.assertRaises(ValueError):
                self.env.apply_action(action)

    def test_invalid_value(self):
        """测试2：非法动作数值"""

        for value in [np.nan, np.inf, -np.inf]:

            action = self.action.copy()
            action[0] = value

            with self.assertRaises(ValueError):
                self.env.apply_action(action)

    def test_joint_control(self):
        """测试3：关节控制指令下发"""

        action = self.action.copy()

        action[0] += 0.1
        action[1] += 0.1

        self.env.apply_action(action)

        np.testing.assert_allclose(
            self.env.data.ctrl[:7],
            action[:7],
            atol=1e-6,
            rtol=0
        )

    def test_joint_clipping(self):
        """测试4：关节控制量限幅"""

        for value in [-100.0, 100.0]:

            action = self.action.copy()
            action[:7] = value

            expected = np.clip(
                action[:7],
                self.env.jnt_range[:, 0],
                self.env.jnt_range[:, 1]
            )

            self.env.apply_action(action)

            np.testing.assert_allclose(
                self.env.data.ctrl[:7],
                expected,
                atol=1e-6,
                rtol=0
            )

    def test_gripper_control(self):
        """测试5：夹爪控制量转换"""

        for g in [-0.5, 0.0, 0.25, 0.5, 0.75, 1.0, 1.5]:

            action = self.action.copy()
            action[7] = g

            expected = (
                GRIP_CLOSE
                + np.clip(g, 0.0, 1.0)
                * (GRIP_OPEN - GRIP_CLOSE)
            )

            self.env.apply_action(action)

            self.assertAlmostEqual(
                self.env.data.ctrl[7],
                expected,
                places=6
            )

    def test_step_schedule(self):
        """测试6：物理仿真步数调度"""

        actual_steps = []

        for _ in range(15):

            before = self.env.sim_step_count

            self.env.apply_action(self.action)

            n_steps = self.env.sim_step_count - before

            actual_steps.append(n_steps)

        expected_steps = [33, 33, 34] * 5

        print("\n实际仿真步数:", actual_steps)

        self.assertEqual(actual_steps, expected_steps)

        self.assertEqual(
            self.env.sim_step_count, 500
        )

        self.assertEqual(
            self.env.control_step_count, 15
        )

    def test_simulation_time(self):
        """测试7：累计仿真时间"""

        start_time = self.env.data.time

        for i in range(150):

            self.env.apply_action(self.action)

            actual_time = self.env.data.time - start_time

            expected_time = (
                (i + 1) / self.env.control_hz
            )

            # 累计误差不超过一个物理仿真步长
            self.assertLessEqual(
                abs(actual_time - expected_time),
                self.env.sim_dt + 1e-9
            )

        self.assertAlmostEqual(
            self.env.data.time - start_time,
            10.0,
            places=6
        )

        print("\n累计仿真时间:", 
              self.env.data.time - start_time)

    def test_reset_counters(self):
        """测试8：计数器重置"""

        for _ in range(5):
            self.env.apply_action(self.action)

        for randomize in [False, True]:

            self.env.reset(randomize=randomize)

            self.assertEqual(
                self.env.control_step_count, 0
            )

            self.assertEqual(
                self.env.sim_step_count, 0
            )

            self.assertAlmostEqual(
                self.env.data.time, 0.0
            )

            self.env.apply_action(
                self.env.get_robot_state()
            )

            self.assertEqual(
                self.env.sim_step_count, 33
            )


if __name__ == "__main__":
    unittest.main(verbosity=2)