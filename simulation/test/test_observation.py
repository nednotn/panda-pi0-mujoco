import unittest
import numpy as np
import mujoco

from pi0_mujoco_grasp.environment import PandaGraspEnv


class TestObservation(unittest.TestCase):

    def setUp(self):
        """初始化仿真环境"""
        self.env = PandaGraspEnv()
        self.addCleanup(self.env.close)
        self.env.reset(randomize=True, seed=42)

    def test_robot_state(self):
        """测试1：机器人本体状态"""

        state = self.env.get_robot_state()

        # 检查数据格式
        self.assertEqual(state.shape, (8,))
        self.assertEqual(state.dtype, np.float32)
        self.assertTrue(np.all(np.isfinite(state)))

        # 检查七个关节的实际位置
        np.testing.assert_allclose(
            state[:7],
            self.env.data.qpos[:7],
            atol=1e-6,
            rtol=0
        )

        # 检查夹爪状态范围
        self.assertTrue(0.0 <= state[7] <= 1.0)

        print("\n机器人本体状态:", state)

    def test_gripper_state(self):
        """测试2：夹爪状态归一化"""

        # 手指1位置、手指2位置、预期归一化状态
        test_cases = [
            (0.04, 0.04, 1.0),
            (0.03, 0.03, 0.75),
            (0.02, 0.02, 0.5),
            (0.01, 0.01, 0.25),
            (0.00, 0.00, 0.0),
            (0.01, 0.03, 0.5)
        ]

        for finger1, finger2, expected in test_cases:

            self.env.data.qpos[7] = finger1
            self.env.data.qpos[8] = finger2

            mujoco.mj_forward(
                self.env.model, self.env.data
            )

            state = self.env.get_robot_state()

            self.assertAlmostEqual(
                float(state[7]),
                expected,
                places=6
            )

    def test_camera_images(self):
        """测试3：双相机图像"""

        images = self.env.get_camera_images()

        self.assertEqual(
            set(images.keys()),
            {"front", "wrist"}
        )

        for name, img in images.items():

            # 检查图像格式
            self.assertEqual(img.shape, (256, 256, 3))
            self.assertEqual(img.dtype, np.uint8)

            # 检查图像是否为单一颜色
            self.assertGreater(np.std(img), 0)

            print(f"\nCamera: {name}")
            print("Shape:", img.shape)
            print("Dtype:", img.dtype)

        # 两个相机应具有不同的视角
        self.assertFalse(
            np.array_equal(
                images["front"],
                images["wrist"]
            )
        )

    def test_observation(self):
        """测试4：完整观测字典"""

        observation = self.env.get_observation()

        expected_keys = {
            "observation.state",
            "observation.images.front",
            "observation.images.wrist"
        }

        self.assertEqual(
            set(observation.keys()),
            expected_keys
        )

        state = observation["observation.state"]
        front = observation["observation.images.front"]
        wrist = observation["observation.images.wrist"]

        self.assertEqual(state.shape, (8,))
        self.assertEqual(state.dtype, np.float32)

        self.assertEqual(front.shape, (256, 256, 3))
        self.assertEqual(front.dtype, np.uint8)

        self.assertEqual(wrist.shape, (256, 256, 3))
        self.assertEqual(wrist.dtype, np.uint8)

        np.testing.assert_array_equal(
            state,
            self.env.get_robot_state()
        )

    def test_image_independence(self):
        """测试5：历史图像不会被后续渲染覆盖"""

        images1 = self.env.get_camera_images()

        front_backup = images1["front"].copy()
        wrist_backup = images1["wrist"].copy()

        # 检查两个相机是否共享图像内存
        self.assertFalse(
            np.shares_memory(
                images1["front"],
                images1["wrist"]
            )
        )

        # 改变仿真场景并重新渲染
        self.env.reset(randomize=True, seed=100)
        images2 = self.env.get_camera_images()

        # 检查两次渲染是否共享图像内存
        for name in ["front", "wrist"]:
            self.assertFalse(
                np.shares_memory(
                    images1[name],
                    images2[name]
                )
            )

        # 检查第一次获取的图像是否保持不变
        np.testing.assert_array_equal(
            images1["front"],
            front_backup
        )

        np.testing.assert_array_equal(
            images1["wrist"],
            wrist_backup
        )

    def test_environment_state(self):
        """测试6：获取观测不会改变仿真状态"""

        qpos_before = self.env.data.qpos.copy()
        qvel_before = self.env.data.qvel.copy()
        ctrl_before = self.env.data.ctrl.copy()
        time_before = self.env.data.time

        # 连续获取多次观测
        for _ in range(3):
            self.env.get_observation()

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