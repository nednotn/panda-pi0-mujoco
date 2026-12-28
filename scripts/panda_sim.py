"""MuJoCo end of the SSH rollout. Only the original simulation applies controls."""
import base64
import contextlib
import hashlib
import json
import os
from pathlib import Path
import sys
import zlib

ROOT = Path(__file__).resolve().parents[1]
os.chdir(ROOT)
sys.path.insert(0, str(ROOT))
os.environ.setdefault("DISPLAY", ":0")
os.environ.update(MUJOCO_GL="glfw", LIBGL_ALWAYS_SOFTWARE="1", LP_NUM_THREADS="3")
import mujoco
import numpy as np
from pi0_mujoco_grasp.environment import PandaGraspEnv
from pi0_mujoco_grasp.app import PLATE_XY, SCENE

COLORS = ("red", "blue")


def image_packet(env):
    obs = env.get_observation()
    images = [obs["observation.images." + key] for key in ("front", "wrist")]
    if any(im.shape != (256, 256, 3) or im.dtype != np.uint8 for im in images):
        raise ValueError("Invalid RGB observation")
    pixels = b"".join(im.tobytes() for im in images)
    return {"rgb": base64.b64encode(zlib.compress(pixels, 1)).decode("ascii"),
            "state": obs["observation.state"].tolist()}


def sample(env, finger_ids):
    touching = {c: set() for c in COLORS}
    for contact in env.data.contact[:env.data.ncon]:
        a, b = int(contact.geom1), int(contact.geom2)
        for color, geom in env.cube_geom_ids.items():
            if geom in (a, b):
                body = int(env.model.geom_bodyid[b if a == geom else a])
                if body in finger_ids:
                    touching[color].add(body)
    return {"time": float(env.data.time), "state": env.get_robot_state().tolist(),
            "tcp": env.site_pose()[0].tolist(),
            "cubes": {c: env.cube_pos(c).tolist() for c in COLORS},
            "finger_contacts": {c: len(touching[c]) for c in COLORS},
            "on_plate": {c: bool(env.check_success(c)) for c in COLORS}}


def send(**data):
    print(json.dumps(data, allow_nan=False, separators=(",", ":")), flush=True)


def main():
    env = PandaGraspEnv()
    try:
        finger_ids = {env.model.body(side + "_finger").id for side in ("left", "right")}
        if env.control_hz != 15 or len(finger_ids) != 2:
            raise RuntimeError("Simulator interface changed")
        # Warm up the first render before resetting the scene for either instruction.
        env.get_camera_images()
        sources = [Path(__file__), Path(SCENE), Path(SCENE).with_name("panda_pick.xml"),
                   Path("pi0_mujoco_grasp/environment.py"), Path("pi0_mujoco_grasp/app.py")]
        send(ready=True, mujoco=mujoco.__version__, numpy=np.__version__, fps=env.control_hz,
             dt=env.sim_dt, plate=np.asarray(PLATE_XY).tolist(), joint_bounds=env.jnt_range.tolist(),
             source_sha256={p.name: hashlib.sha256(p.read_bytes()).hexdigest() for p in sources})
        active = None
        for line in sys.stdin:
            req = json.loads(line)
            episode = req["id"]
            step = req["step"]
            if req["op"] == "reset":
                if step != 0 or active is not None:
                    raise ValueError("Invalid reset")
                with contextlib.redirect_stdout(sys.stderr):
                    if "initial_xy" in req:
                        env.reset(randomize=False)
                        for color in COLORS:
                            xy = np.asarray(req["initial_xy"][color], dtype=np.float64)
                            if xy.shape != (2,) or not np.isfinite(xy).all():
                                raise ValueError("Invalid saved cube position")
                            addr = env.cube_qadrs[color]
                            env.data.qpos[addr:addr+2] = xy
                        mujoco.mj_forward(env.model, env.data)
                    else:
                        env.reset(randomize=True, seed=int(req["scene"]))
                active = episode
                send(id=active, step=0, initial=sample(env, finger_ids), obs=image_packet(env))
                continue
            if req["op"] != "advance" or episode != active or step != env.control_step_count:
                raise ValueError("Stale episode or observation")
            actions = np.asarray(req["actions"], dtype=np.float32)
            if (actions.ndim != 2 or actions.shape[1] != 8 or not 1 <= len(actions) <= 50
                    or step + len(actions) > 168 or not np.isfinite(actions).all()):
                raise ValueError("Invalid action chunk")
            trace = []
            for action in actions:
                env.apply_action(action)
                row = sample(env, finger_ids)
                row["ctrl"] = env.data.ctrl.copy().tolist()
                if abs(row["time"] - env.control_step_count / 15) > env.sim_dt + 1e-6:
                    raise RuntimeError("Simulator time drift")
                trace.append(row)
            done = env.control_step_count == 168
            send(id=active, step=env.control_step_count, trace=trace,
                 obs=None if done else image_packet(env))
            if done:
                active = None
    finally:
        env.close()


if __name__ == "__main__":
    main()
