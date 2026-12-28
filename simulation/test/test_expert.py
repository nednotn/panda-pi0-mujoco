import unittest
import numpy as np

from pi0_mujoco_grasp.environment import PandaGraspEnv
from pi0_mujoco_grasp.expert_policy import ExpertPolicy


class TestExpertPolicy(unittest.TestCase):

    def setUp(self):
        self.env = PandaGraspEnv()
        self.policy = ExpertPolicy()

    def test_waypoints(self):
        """测试1：规划路点的完整性"""

        self.env.reset(randomize=True, seed=42)
        waypoints = self.policy.plan(self.env)

        expected_names = [
            "home",
            "pregrasp",
            "grasp",
            "lift",
            "above_plate",
            "place",
            "retreat"
        ]

        actual_names = [name for name, q, err in waypoints]

        # 检查路点名称及顺序
        self.assertEqual(actual_names, expected_names)

        for name, q, err in waypoints:

            # 检查关节向量维度
            self.assertEqual(q.shape, (7,))

           # 检查关节向量是否存在NaN或Inf
            self.assertTrue(np.all(np.isfinite(q)))

            # 检查IK位置误差
            if name != "home":
                self.assertIsNotNone(err)
                self.assertTrue(np.isfinite(err))
                self.assertLess(err, 1e-3)

    def test_dynamic_plan(self):
        """测试2：不同方块位置产生不同的抓取路点"""

        self.env.reset(randomize=True, seed=42)
        pos1 = self.env.cube_pos().copy()

        plan1 = {
            name: q.copy()
            for name, q, err in self.policy.plan(self.env)
        }

        self.env.reset(randomize=True, seed=100)
        pos2 = self.env.cube_pos().copy()

        plan2 = {
            name: q.copy()
            for name, q, err in self.policy.plan(self.env)
        }

        print("\n方块位置1:", pos1)
        print("方块位置2:", pos2)

        self.assertFalse(np.allclose(pos1, pos2))

        for name in ["pregrasp", "grasp", "lift"]:
            self.assertFalse(
                np.allclose(plan1[name], plan2[name]),
                msg=f"{name} 路点未随方块位置改变"
            )

    def test_reproducibility(self):
        """测试3：相同场景下规划结果具有可复现性"""

        self.env.reset(randomize=True, seed=42)
        plan1 = [
            (name, q.copy(), err)
            for name, q, err in self.policy.plan(self.env)
        ]

        self.env.reset(randomize=True, seed=42)
        plan2 = self.policy.plan(self.env)

        self.assertEqual(len(plan1), len(plan2))

        for wp1, wp2 in zip(plan1, plan2):

            name1, q1, err1 = wp1
            name2, q2, err2 = wp2

            self.assertEqual(name1, name2)

            np.testing.assert_allclose(
                q1,
                q2,
                atol=1e-6,
                rtol=0
            )

            if err1 is not None:
                self.assertAlmostEqual(err1, err2)

    def test_robot_state(self):
        """测试4：规划不改变机器人实际状态"""

        self.env.reset(randomize=True, seed=42)

        qpos_before = self.env.data.qpos.copy()
        qvel_before = self.env.data.qvel.copy()
        ctrl_before = self.env.data.ctrl.copy()
        time_before = self.env.data.time

        self.policy.plan(self.env)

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

    def test_cube_state(self):
        """测试5：规划不改变方块位置及姿态"""

        self.env.reset(randomize=True, seed=42)

        adr = self.env.cube_qadr
        cube_before = self.env.data.qpos[adr:adr + 7].copy()

        self.policy.plan(self.env)

        cube_after = self.env.data.qpos[adr:adr + 7].copy()

        np.testing.assert_array_equal(
            cube_before, cube_after
        )


if __name__ == "__main__":
    unittest.main(verbosity=2)

# python3 -m unittest discover -s test -p "test_expert.py" -v