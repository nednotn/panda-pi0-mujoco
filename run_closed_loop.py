"""Windows controller for two private SSH streams, using only the standard library."""
import argparse
import base64
from contextlib import contextmanager
from datetime import datetime, timezone
import hashlib
import json
import math
import os
import re
from pathlib import Path
import random
import statistics
import subprocess
import time
import zlib

ROOT = Path(__file__).resolve().parent
VM = os.getenv("PANDA_VM_ROOT", "/home/robot/pi0_mujoco_grasp")
SERVER = os.getenv("PANDA_SERVER_ROOT", "/home/robot/vla_project")
PYTHON = "python"
if not all(re.fullmatch(r"/[A-Za-z0-9_./-]+", p) for p in (SERVER, VM)):
    raise ValueError("Set absolute remote project paths without spaces")
SSH = Path(os.environ.get("SystemRoot", "C:/Windows")) / "System32/OpenSSH/ssh.exe"
COLORS = ("red", "blue")
STEPS = 168


def write_json(path, value):
    path.write_text(json.dumps(value, allow_nan=False, indent=2) + "\n", encoding="utf-8")


@contextmanager
def worker(host, command, folder):
    log = folder / (host + ".log")
    with log.open("wb") as err:
        p = subprocess.Popen([str(SSH), "-T", "-o", "BatchMode=yes", "-o", "ConnectTimeout=15",
                              "-o", "ServerAliveInterval=15", "-o", "ServerAliveCountMax=3",
                              host, command], stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=err)
        def exchange(data=None):
            if data is not None:
                p.stdin.write(json.dumps(data, allow_nan=False, separators=(",", ":")).encode() + b"\n")
                p.stdin.flush()
            line = p.stdout.readline()
            if not line:
                raise RuntimeError(host + " closed. " + log.read_text(encoding="utf-8", errors="replace")[-1500:])
            reply = json.loads(line)
            if data is not None:
                expected = data["step"] + (len(data["actions"]) if data.get("op") == "advance" else 0)
                if reply["id"] != data["id"] or reply["step"] != expected:
                    raise RuntimeError("Unexpected response, refusing stale actions")
            return reply
        try:
            ready = exchange()
            if not ready.get("ready"):
                raise RuntimeError(f"{host} did not initialize")
            yield exchange, ready
        finally:
            p.stdin.close()
            try:
                p.wait(timeout=15)
            except subprocess.TimeoutExpired:
                p.terminate()
                p.wait(timeout=10)
            p.stdout.close()


def score(trial, initial, frames, predictions, plate):
    target = trial["target_color"]
    other = "blue" if target == "red" else "red"
    # Report lift only with simultaneous bilateral contact to exclude mere collisions.
    lift = {}
    for color in COLORS:
        heights = [r["cubes"][color][2] - initial["cubes"][color][2] for r in frames]
        contacts = [r["finger_contacts"][color] for r in frames]
        lift[color] = {"peak_rise_mm": round(1000 * max(heights), 2),
                       "touched": max(contacts) > 0, "pinched": max(contacts) == 2,
                       "grasp_lift": any(h >= 0.020 and n == 2 for h, n in zip(heights, contacts))}
    end = frames[-1]
    nearest = min(math.dist(r["tcp"], r["cubes"][target]) for r in frames)
    return {**trial, "success": end["on_plate"][target], "wrong_grasp": lift[other]["grasp_lift"],
            "wrong_on_plate": end["on_plate"][other], "lift": lift,
            "target_final_xy_distance_mm": round(1000 * math.dist(end["cubes"][target][:2], plate), 2),
            "min_tcp_target_distance_mm": round(1000 * nearest, 2),
            "gripper_clipped_steps": sum(not 0 <= r["raw"][7] <= 1 for r in frames),
            "joint_clipped_steps": sum(any(abs(a-b)>1e-6 for a,b in zip(r["raw"][:7],r["ctrl"][:7]))
                                       for r in frames),
            "steps": len(frames), "sim_seconds": round(end["time"], 5), "requests": len(predictions),
            "median_policy_ms": round(1000 * statistics.median(r["seconds"] for r in predictions), 1)}


def check_initial(packet, trial, positions, raw):
    import numpy as np
    for c in COLORS:
        if packet["initial"]["cubes"][c][:2] != positions[c]:
            raise ValueError("Simulator did not restore historical cube coordinates")
    name = "seed_%06d" % trial["scene_seed"]
    with np.load(raw / name / (trial["target_color"]+".npz"), allow_pickle=False) as demo:
        rgb = zlib.decompress(base64.b64decode(packet["obs"]["rgb"], validate=True))
        if (rgb != demo["front"][0].tobytes() + demo["wrist"][0].tobytes()
                or demo["state"][0].tolist() != packet["obs"]["state"]
                or demo["task"].item() != trial["instruction"]):
            raise ValueError("Initial inputs differ from the original demonstration " + trial["id"])


def episode(sim, policy, trial, interval, folder, plate, positions=None, raw=None, noise_base=42):
    key = trial["id"]
    work = folder / key
    work.mkdir()
    request = dict(op="reset", id=key, scene=trial["scene_seed"], step=0)
    if positions is not None:
        request["initial_xy"] = positions
    packet = sim(request)
    if positions is not None:
        check_initial(packet, trial, positions, raw)
    initial = packet["initial"]
    write_json(work / "initial.json", initial)
    initial_hash = hashlib.sha256(json.dumps(packet["obs"], sort_keys=True).encode()).hexdigest()
    frames, predictions = [], []
    while len(frames) < STEPS:
        step = len(frames)
        obs = packet["obs"]
        if obs["state"] != (frames[-1] if frames else initial)["state"]:
            raise RuntimeError("State and camera observation are out of sync")
        (work / f"{step:03d}.rgb.z").write_bytes(base64.b64decode(obs["rgb"], validate=True))
        # No scene coordinates, target ground truth or expert action go into the model.
        noise_seed = noise_base + step
        t0 = time.perf_counter()
        pred = policy(dict(id=hashlib.sha256(key.encode()).hexdigest()[:16], step=step, obs=obs,
                           task=trial["instruction"], noise_seed=noise_seed))
        pred.update(noise_seed=noise_seed, roundtrip_seconds=time.perf_counter() - t0)
        predictions.append(pred)
        if len(pred["actions"]) != 50 or any(len(a) != 8 or not all(map(math.isfinite, a))
                                            for a in pred["actions"]):
            raise ValueError("Invalid model output")
        actions = pred["actions"][:min(interval, STEPS-step)]
        packet = sim(dict(op="advance", id=key, step=step, actions=actions))
        if len(packet["trace"]) != len(actions):
            raise RuntimeError("Incomplete control trace")
        for r, a in zip(packet["trace"], actions):
            r["raw"] = a
            frames.append(r)
    if packet["obs"] is not None or abs(frames[-1]["time"]-11.2)>0.00201:
        raise RuntimeError("Invalid episode boundary")
    write_json(work / "predictions.json", predictions)
    write_json(work / "trace.json", frames)
    result = score(trial, initial, frames, predictions, plate)
    result["observation_sha256"] = initial_hash
    result["initial_tokens"] = predictions[0]["tokens"]
    write_json(work / "result.json", result)
    return result


def summary(rows):
    pairs = {}
    for r in rows:
        pairs.setdefault(r["scene_seed"], {})[r["target_color"]] = r
    paired = [p for p in pairs.values() if len(p) == 2]
    return {"completed": len(rows), "successes": sum(r["success"] for r in rows),
            "by_color": {c: {"success": sum(r["success"] for r in rows if r["target_color"] == c),
                             "total": sum(r["target_color"] == c for r in rows)} for c in COLORS},
            "wrong_grasps": sum(r["wrong_grasp"] for r in rows),
            "wrong_on_plate": sum(r["wrong_on_plate"] for r in rows),
            "both_successful": sum(all(r["success"] for r in p.values()) for p in paired),
            "paired_scenes": len(paired),
            "identical_initial_observations": sum(p["red"]["observation_sha256"] ==
                                                   p["blue"]["observation_sha256"] for p in paired),
            "distinct_instruction_tokens": sum(p["red"]["initial_tokens"] !=
                                               p["blue"]["initial_tokens"] for p in paired)}
