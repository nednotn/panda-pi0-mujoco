#!/.venv/bin/activate
'''重写PandaPickPlace中的方块位置初始化方法'''
from .app import PandaPickPlace, GRIP_OPEN, GRIP_CLOSE
from .pi0_policy_stub import PLATE_XY
import mujoco
import numpy as np

cube_names = {
    "red": ("cube_free", "cube_geom"),
    "blue": ("blue_cube_free", "blue_cube_geom")
}

class PandaGraspEnv(PandaPickPlace):
    def __init__(self):
        super().__init__()
        # 方块管理
        self.cube_qadrs = {}
        # 图像相关参数
        self.image_height = 256
        self.image_width = 256
        self.renderer = None
        # 仿真控制参数
        self.control_hz = 15
        self.sim_dt = self.model.opt.timestep
        self.control_step_count = 0
        self.sim_step_count = 0
        # 成功判定相关
        self.plate_geom_id = mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_GEOM, "plate_geom")
        self.cube_geom_ids = {
            "red": mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_GEOM, "cube_geom"),
            "blue": mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_GEOM, "blue_cube_geom")
        }

        # 
        for color, (joint_name, geom_name) in cube_names.items():
            joint_id = mujoco.mj_name2id(
                self.model,
                mujoco.mjtObj.mjOBJ_JOINT,
                joint_name
            )

            geom_id = mujoco.mj_name2id(
                self.model,
                mujoco.mjtObj.mjOBJ_GEOM,
                geom_name
            )

            if joint_id == -1 or geom_id == -1:
                raise RuntimeError(f"未找到{color}方块模型")

            self.cube_qadrs[color] = int(
                self.model.jnt_qposadr[joint_id]
            )


    def reset(self, randomize=False, seed=None, swap_positions=False):
        super().reset()
        # randomize = True 进行随机位置生成，如果不指定seed会默认采用操作系统的随机熵
        if randomize:
            # 1. 创建随机数生成器
            rng = np.random.default_rng(seed)
            #x = rng.uniform(0.20, 0.70)     # x = rng.uniform(0.30, 0.60)
            #y = rng.uniform(-0.27, -0.02)   # y = rng.uniform(-0.22, -0.02)
            # 防止两个方块生成位置重叠
            for _ in range(1000):
                #red_xy = rng.uniform([0.23,-0.27], [0.67,-0.02])    #[0.20,-0.27], [0.70,-0.02]出现失误
                #blue_xy = rng.uniform([0.23,-0.27], [0.67,-0.02])
                # 第一次模型训练有误，修改范围
                #red_xy = rng.uniform([0.32,-0.20], [0.58,-0.05])
                #blue_xy = rng.uniform([0.32,-0.20], [0.58,-0.05])
                # pi0 第二阶段
                red_xy = rng.uniform([0.23,-0.27], [0.67,-0.02])
                blue_xy = rng.uniform([0.23,-0.27], [0.67,-0.02])


                distance = np.linalg.norm(red_xy-blue_xy)
                if distance>=0.085:
                    break
            # 2. 修改self.data.qpos，x y z...
            red_qadr = self.cube_qadrs["red"]
            blue_qadr = self.cube_qadrs["blue"]
            if swap_positions:
                red_xy, blue_xy = blue_xy.copy(), red_xy.copy()
            self.data.qpos[red_qadr:red_qadr+2] = red_xy
            self.data.qpos[blue_qadr:blue_qadr+2] = blue_xy
            # 3. 调用mj_forward更新仿真状态
            mujoco.mj_forward(self.model, self.data)
            print(f'当前red和blue方块的位置：{self.cube_pos()}，{self.cube_pos("blue")}')

        self.control_step_count = 0
        self.sim_step_count = 0

    def cube_pos(self, color="red")->np.ndarray:
        '''重写父类方法，可以指定颜色'''
        if color not in self.cube_qadrs:
            raise ValueError(f"未知的方块颜色{color}")

        adr = self.cube_qadrs[color]
        return self.data.qpos[adr:adr+3].copy()

    def get_robot_state(self)->np.ndarray:
        '''获取机器人当前的8维本体状态'''
        q = self.data.qpos[:7].copy()
        finger1 = self.data.qpos[7]
        finger2 = self.data.qpos[8]
        # 计算夹爪实际开合程度，并且归一化
        gripper = (finger1 + finger2) / 0.08
        gripper = np.clip(gripper, 0.0, 1.0)
        # 拼接为8维状态向量
        state = np.concatenate([q, [gripper]])
        return state.astype(np.float32)

    def get_camera_images(self):
        # 首次调用时初始化渲染器
        if self.renderer is None:
            self.renderer = mujoco.Renderer(self.model, 
                height=self.image_height, width=self.image_width)
        # 获取外部固定相机图像
        self.renderer.update_scene(self.data, camera="front")
        front_image = self.renderer.render()
        # 获取腕部相机图像
        self.renderer.update_scene(self.data, camera="wrist_cam")
        wrist_image = self.renderer.render()

        return {
            "front": front_image,
            "wrist": wrist_image
        }

    def close(self):
        '''完成渲染后，释放渲染器renderer资源'''
        if self.renderer is not None:
            if hasattr(self.renderer, "close"):
                self.renderer.close()

            self.renderer = None

    def get_observation(self):
        '''调用get_robot_state()和get_camera_images()'''
        state = self.get_robot_state()
        images = self.get_camera_images()

        return {
            'observation.state': state,
            'observation.images.front': images["front"],
            'observation.images.wrist': images["wrist"]
        }

    def apply_action(self, action: np.ndarray)->None:
        '''执行8维动作，推进一个控制周期的物理仿真'''
        # 1. 检查动作是否合法
        action = np.asarray(action, dtype=np.float64)
        if action.shape != (8,):
            raise ValueError("动作必须为8维向量")
        if not np.all(np.isfinite(action)):
            raise ValueError("动作中存在NaN或Inf")
        
        # 2. 对机械臂关节目标位置进行限幅
        q = np.clip(action[:7], self.jnt_range[:, 0], self.jnt_range[:, 1])
        # 3. 将夹爪控制量从0-1转为0-255
        g = np.clip(action[7], 0.0, 1.0)
        gripper_ctrl = GRIP_CLOSE + g*(GRIP_OPEN-GRIP_CLOSE)
        # 4. 下发控制指令
        self.data.ctrl[:7] = q
        self.data.ctrl[7] = gripper_ctrl
        # 5. 更新控制周期计数
        self.control_step_count += 1
        # 6. 计算当前理论累积物理仿真步数
        target_sim_steps = int(self.control_step_count/(self.control_hz*self.sim_dt)+1e-9)
        # 7. 计算本次需要推进的物理仿真步数，并且推进仿真
        n_steps = target_sim_steps -self.sim_step_count
        self.step(n_steps)
        self.sim_step_count += n_steps
        mujoco.mj_forward(self.model, self.data)

    def check_success(self, target_color="red")->bool:
        '''判断是否成功放置到盘子上'''
        # 1. 距离判定
        cube_pos = self.cube_pos(target_color)
        distance_xy = np.linalg.norm(cube_pos[:2]-PLATE_XY)

        if distance_xy >= 0.08:
            return False
        # 2. 接触判定
        for i in range(self.data.ncon): # num of contactings
            contact = self.data.contact[i]  # get the contact info
            geom_pair = {contact.geom1, contact.geom2}

            if geom_pair == {self.cube_geom_ids[target_color], self.plate_geom_id}:
                return True

        return False

    def plate_pos(self):
        '''后续如果想要实现盘子的位置随机，可以继续实现'''
        pass

    