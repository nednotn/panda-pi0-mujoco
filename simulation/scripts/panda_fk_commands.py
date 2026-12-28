"""Headless command-space TCP comparison. No simulation steps or rendering."""
import sys,hashlib,json
from pathlib import Path
import numpy as np
import mujoco

scene=Path(__file__).resolve().parents[1]/"models/franka_emika_panda/scene_pickplace.xml"
req=json.loads(sys.stdin.buffer.readline())
for p in [scene,scene.with_name("panda_pick.xml")]:
    assert hashlib.sha256(p.read_bytes()).hexdigest()==req['hashes'][p.name]
assert mujoco.__version__==req['version']
model=mujoco.MjModel.from_xml_path(str(scene))
data=mujoco.MjData(model)
site=model.site("tcp").id
assert site>=0
qs=np.asarray(req["q"])
assert qs.ndim==2 and qs.shape[1]==7 and np.isfinite(qs).all()
xyz=[]
for q in qs:
    data.qpos[:7]=q
    mujoco.mj_forward(model,data)
    xyz.append(data.site_xpos[site].tolist())
print(json.dumps(xyz,allow_nan=False))
