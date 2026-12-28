"""VM-only wrapper for the existing SSH simulator. Run from the simulation project root."""
from pathlib import Path
import os
import sys
import time

sys.path.insert(0, str(Path.cwd() / 'scripts'))
auth = Path('/run/user') / str(os.getuid()) / 'gdm/Xauthority'
if auth.is_file():
    os.environ.setdefault('XAUTHORITY', str(auth))
import panda_sim
import mujoco.viewer


class LiveEnv(panda_sim.PandaGraspEnv):
    window = None

    def get_camera_images(self, *args, **kwargs):
        images = super().get_camera_images(*args, **kwargs)
        if self.window is None:
            self.window = mujoco.viewer.launch_passive(self.model, self.data)
            with self.window.lock():
                cam = self.window.cam
                cam.lookat[:] = [0.45, 0, 0.18]
                cam.distance, cam.azimuth, cam.elevation = 1.45, 90, -32
        self.window.sync()
        return images

    def apply_action(self, action):
        if not self.window.is_running():
            raise RuntimeError('Viewer closed')
        start = time.monotonic()
        result = super().apply_action(action)
        self.window.sync()
        time.sleep(max(0, 1 / self.control_hz - (time.monotonic() - start)))
        return result

    def close(self):
        if self.window is not None:
            self.window.close()
        super().close()


if __name__ == '__main__':
    panda_sim.PandaGraspEnv = LiveEnv
    panda_sim.main()
