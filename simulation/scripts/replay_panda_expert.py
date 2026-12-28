"""Positive control on the VM using training scene 1. Writes one JSON report to stdout."""
import base64
import json
import math
from pathlib import Path
import subprocess
import sys
import zlib

import numpy as np


ROOT = Path(__file__).resolve().parents[1]


def main():
    child = subprocess.Popen([sys.executable, "-u", str(ROOT / "scripts/panda_sim.py")],
                             stdin=subprocess.PIPE, stdout=subprocess.PIPE, text=True, cwd=ROOT)

    def request(**message):
        if message:
            print(json.dumps(message, allow_nan=False), file=child.stdin, flush=True)
        return json.loads(child.stdout.readline())

    report = {"scene": 1, "source": "training expert replay", "trials": {}}
    try:
        report["sim"] = request()
        for color in ("red", "blue"):
            with np.load(ROOT / f"raw_dataset/seed_000001/{color}.npz", allow_pickle=False) as data:
                a, state = data["action"], data["state"]
                if a.shape != (168, 8) or state.shape != a.shape:
                    raise ValueError("Unexpected demonstration")
                init = request(op="reset", id=color, step=0, scene=1)
                pixels = zlib.decompress(base64.b64decode(init["obs"]["rgb"], validate=True))
                rgb = np.frombuffer(pixels, dtype=np.uint8).reshape(2, 256, 256, 3)
                diff = {name: int(np.max(np.abs(im.astype(int)-data[name][0])))
                        for im, name in zip(rgb, ("front", "wrist"))}
            trace = []
            for s in range(0, 168, 10):
                pack = request(op="advance", id=color, step=s, actions=a[s:s+10].tolist())
                if pack["step"] != min(s+10, 168) or pack["id"] != color:
                    raise ValueError("Replay step mismatch")
                trace.extend(pack["trace"])
            obs = [init["obs"]["state"]] + [r["state"] for r in trace[:-1]]
            err = float(np.max(np.abs(np.asarray(obs) - state)))
            target = init["initial"]["cubes"][color]
            close = next(i for i,r in enumerate(trace) if r["ctrl"][-1] <= 0.5*255)
            gap = math.dist(trace[close]["tcp"][:2], target[:2])
            lifts = sum(r["finger_contacts"][color] == 2 and r["cubes"][color][2]-target[2] >= 0.02
                        for r in trace)
            end = trace[-1]["on_plate"]
            report["trials"][color] = dict(initial_max_rgb_diff=diff, steps=len(trace),
                                            max_pre_action_state_error=err, lift_steps=lifts,
                                            close_step=close+1, close_error_mm=round(1000*gap, 2),
                                            min_measured_opening=min(r["state"][-1] for r in trace),
                                            final_on_plate=end)
            if max(diff.values()) or err > 1e-6 or not lifts or not end[color] or sum(end.values()) != 1:
                raise ValueError(f"Expert replay mismatch: {report}")
    finally:
        child.stdin.close()
        child.wait(timeout=15)
    if child.returncode:
        raise RuntimeError("Simulator exited abnormally")
    print(json.dumps(report, allow_nan=False, indent=2))


if __name__ == "__main__":
    main()
