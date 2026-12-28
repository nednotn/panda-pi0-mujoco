import unittest
import numpy as np

from pi0_mujoco_grasp.environment import PandaGraspEnv


class TestReset(unittest.TestCase):

    def setUp(self):
        """每个测试方法执行前初始化环境"""
        self.env = PandaGraspEnv()

    def test_default_reset(self):
        """测试1：默认重置能够恢复方块的初始位置"""

        self.env.reset(randomize=True, seed=42)
        self.env.reset(randomize=False)

        expected_pos = np.array([0.45, -0.12, 0.022])
        actual_pos = self.env.cube_pos()

        print("\n默认方块位置:", actual_pos)

        np.testing.assert_allclose(
            actual_pos, expected_pos, atol=1e-6, rtol=0
        )

    def test_random_reset(self):
        """测试2：随机重置能够改变方块位置"""

        self.env.reset(randomize=False)
        default_pos = self.env.cube_pos().copy()

        positions = []

        for seed in range(10):
            self.env.reset(randomize=True, seed=seed)
            pos = self.env.cube_pos().copy()
            positions.append(pos)

            print(f"\nSeed {seed}: {pos}")

            # 检查X、Y坐标是否在指定范围内
            self.assertTrue(0.40 <= pos[0] <= 0.50)
            self.assertTrue(-0.17 <= pos[1] <= -0.07)

            # 检查Z坐标是否保持不变
            self.assertAlmostEqual(pos[2], default_pos[2])

            # 检查随机位置是否不同于默认位置
            self.assertFalse(np.allclose(pos, default_pos))

        # 检查10次随机化是否产生了不同位置
        unique_pos = np.unique(positions, axis=0)
        self.assertEqual(len(unique_pos), 10)

    def test_same_seed(self):
        """测试3：相同随机种子能够复现相同位置"""

        self.env.reset(randomize=True, seed=42)
        pos1 = self.env.cube_pos().copy()

        self.env.reset(randomize=True, seed=100)

        self.env.reset(randomize=True, seed=42)
        pos2 = self.env.cube_pos().copy()

        print("\n第一次随机位置:", pos1)
        print("第二次随机位置:", pos2)

        np.testing.assert_array_equal(pos1, pos2)

    def test_robot_state(self):
        """测试4：方块随机化不影响机器人初始状态"""

        self.env.reset(randomize=False)

        # 保存默认的机器人关节状态
        qpos_default = self.env.data.qpos[:7].copy()

        # 保存默认的控制指令
        ctrl_default = self.env.data.ctrl.copy()

        for seed in range(10):
            self.env.reset(randomize=True, seed=seed)

            qpos_random = self.env.data.qpos[:7].copy()
            ctrl_random = self.env.data.ctrl.copy()

            np.testing.assert_array_equal(
                qpos_default, qpos_random
            )

            np.testing.assert_array_equal(
                ctrl_default, ctrl_random
            )

        print("\n机械臂初始关节状态:", qpos_default)
        print("随机化未改变机械臂关节状态及控制指令")


if __name__ == "__main__":
    unittest.main(verbosity=2)