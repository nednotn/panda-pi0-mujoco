#!/
'''修改Pi0PolicyStub，适配随机生成的方块位置'''
'''并且实现policy和environment的解耦，构建专家数据集'''
import numpy as np
import mujoco
from .pi0_policy_stub import Pi0PolicyStub, TOP_DOWN_R, PLATE_XY
from .app import GRIP_OPEN, GRIP_CLOSE

segments = [
            ("home", "pregrasp", 1.8, GRIP_OPEN, GRIP_OPEN),
            ("pregrasp", "grasp", 1.2, GRIP_OPEN, GRIP_OPEN),
            ("grasp", "grasp", 0.8, GRIP_OPEN, GRIP_CLOSE),
            ("grasp", "lift", 1.2, GRIP_CLOSE, GRIP_CLOSE),
            ("lift", "above_plate", 2.2, GRIP_CLOSE, GRIP_CLOSE),
            ("above_plate", "place", 1.2, GRIP_CLOSE, GRIP_CLOSE),
            ("place", "place", 0.8, GRIP_CLOSE, GRIP_OPEN),
            ("place", "retreat", 1.0, GRIP_OPEN, GRIP_OPEN),
            ("retreat", "retreat", 1.0, GRIP_OPEN, GRIP_OPEN),
        ]


class ExpertPolicy(Pi0PolicyStub):
    '''当前实现了方块位置的随机化，后续还可以实现盘子的'''
    def __init__(self):
        super().__init__()
        self.waypoints = []
        self.segments = []
        self.total_duration = None
    
    def plan(self, env, target_color="red"):
        """
        重写plan，使用
        """
        self.waypoints = []
        self.segments = []
        self.total_duration = None
        q_home = env.data.qpos[:7].copy()   # 获取当前广义位置
        z_lift = 0.23
        cube_x, cube_y, _ = env.cube_pos(target_color)
        targets = [
            ("pregrasp", np.array([cube_x, cube_y, z_lift]), TOP_DOWN_R),
            ("grasp",    np.array([cube_x, cube_y, 0.030]), TOP_DOWN_R),
            ("lift",     np.array([cube_x, cube_y, z_lift]), TOP_DOWN_R),
            ("above_plate", np.array([PLATE_XY[0], PLATE_XY[1], z_lift]), TOP_DOWN_R),
            ("place",    np.array([PLATE_XY[0], PLATE_XY[1], 0.070]), TOP_DOWN_R),
            ("retreat",  np.array([PLATE_XY[0], PLATE_XY[1], z_lift]), TOP_DOWN_R),
        ]   
        '''name：操作阶段名称 pos：末端执行器的位置 R：末端执行器的目标旋转矩阵'''
        waypoints = [("home", q_home, None)]
        q = q_home
        qpos_backup = env.data.qpos.copy()
        for name, pos, R in targets:
            q, err = env.ik(pos, R, q0=q) # 逆运动学，根据末端目标位置求解7个关节的角度
            waypoints.append((name, q, np.linalg.norm(err[:3])))
            print("IK %-12s pos_err=%.5f rot_err=%.5f"
                  % (name, np.linalg.norm(err[:3]), np.linalg.norm(err[3:])))

        env.data.qpos = qpos_backup
        mujoco.mj_forward(env.model, env.data)

        self.waypoints = waypoints
        return waypoints

    def build_trajectory(self):
        '''获取阶段+qpos起点终点+g'''
        # 每次调用首先清空self.segments，因为每次的位置不一样
        self.segments = []

        q_dict = {
            name: q.copy() for name,q,_ in self.waypoints
        }
        start_time = 0.0
        end_time = 0.0
        for start, end, duration, g0, g1 in segments:
            end_time += duration
            segment = {
                'start_time': start_time,
                'end_time': end_time,
                'q0': q_dict[start],
                'q1': q_dict[end],
                'g0': g0/255.0,
                'g1': g1/255.0
            }
            self.segments.append(segment)
            start_time = end_time
        self.total_duration = end_time


    def get_action(self, t:float)->np.ndarray:
        '''根据轨迹的相对时间返回8维专家动作'''
        if not self.segments:
            raise RuntimeError("尚未构建专家轨迹")
        # 限制时间范围，防止超出轨迹区间
        t = np.clip(t, 0.0, self.total_duration)
        # 查找当前时刻所在的运动区间
        segment = self.segments[-1].copy()
        for seg in self.segments:
            if seg["start_time"] <= t < seg["end_time"]:
                segment = seg
                break

        # 获取当前阶段的参数
        start_time = segment["start_time"]
        end_time = segment["end_time"]
        q0 = segment["q0"]
        q1 = segment["q1"]
        g0 = segment["g0"]
        g1 = segment["g1"]
        # 计算归一化时间
        u = (t-start_time) / (end_time - start_time)
        u = np.clip(u, 0.0, 1.0)
        # Smoothstep平滑插值系数
        s = 3*u**2 - 2*u**3
        # 计算七个关节的瞬时目标位置，夹爪控制量
        q = q0*(1-s) + q1*s
        g = g0*(1-s) + g1*s
        action = np.concatenate([q,[g]]) # 8维动作向量
        return action.astype(np.float32)

    def is_done(self, t):
        return t>=self.total_duration
