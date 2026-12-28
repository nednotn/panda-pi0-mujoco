"""Check completed SSH rollout logs and export one row per episode without a GPU."""
import argparse
import csv
import hashlib
import json
import math
from pathlib import Path
import statistics
import zlib


def read(path):
    return json.loads(path.read_text(encoding="utf-8"))


def check(ok, where):
    if not ok:
        raise ValueError(f"Trace mismatch: {where}")


def audit(folder):
    protocol = read(folder / "protocol.json")
    summary = read(folder / "summary.json")
    sim = protocol["sim"]
    h = protocol["execute_steps_before_replan"]
    noise_base = protocol.get("noise_base",42)
    check(protocol["noise_seed"]==f"{noise_base} + observation_step", "sampling schedule")
    intervals = list(range(0, 168, h))
    rows = []
    latency = []
    initial = {}
    initial_tokens = {}
    check(len(protocol["trials"]) == len(summary["trials"]), "incomplete run")
    for trial, result in zip(protocol["trials"], summary["trials"]):
        name = trial["id"]
        work = folder / name
        check(all(result[k] == v for k, v in trial.items()), name)
        frames = read(work / "trace.json")
        start = read(work / "initial.json")
        predictions = read(work / "predictions.json")
        check(len(frames) == 168 and [p["step"] for p in predictions] == intervals, name)
        seed = trial["scene_seed"]
        inputs = start["state"], start["cubes"], (work / "000.rgb.z").read_bytes()
        if seed in initial:
            check(inputs == initial[seed], name + " paired scene")
            check(predictions[0]["tokens"] != initial_tokens[seed], name + " instructions")
        else:
            initial[seed] = inputs
            initial_tokens[seed] = predictions[0]["tokens"]
        for p in predictions:
            s = p["step"]
            check(len(zlib.decompress((work / f"{s:03d}.rgb.z").read_bytes())) == 2*256*256*3, name)
            check(p["noise_seed"] == noise_base + s and len(p["actions"]) == 50, name)
            check(p["id"] == hashlib.sha256(name.encode()).hexdigest()[:16], name)
            check(all(p["tokens"] == pred["tokens"] for pred in predictions), name)
            latency.append(p["roundtrip_seconds"])
            for k in range(s, min(s+h, 168)):
                row = frames[k]
                action = p["actions"][k-s]
                check(action == row["raw"] and len(action) == 8, name + " chunk order")
                expected = [min(max(a, lo), hi) for a, (lo, hi) in zip(action, sim["joint_bounds"])]
                expected.append(255 * min(max(action[7], 0), 1))
                check(len(row["ctrl"]) == 8 and max(abs(a-b) for a,b in zip(expected, row["ctrl"])) < 1e-5,
                      name + " controller")
                check(abs(row["time"] - (k+1)/15) < 0.00201, name + " time")
        c = trial["target_color"]
        other = "blue" if c == "red" else "red"
        target = result["lift"][c]
        check(frames[-1]["on_plate"][c] == result["success"], name + " final placement")
        if result["success"]:
            check(math.dist(frames[-1]["cubes"][c][:2], sim["plate"]) < 0.08, name + " plate")
        for color in (c, other):
            caught = any(r["cubes"][color][2] >= start["cubes"][color][2]+0.020
                         and r["finger_contacts"][color] == 2 for r in frames)
            check(caught == result["lift"][color]["grasp_lift"], name + " lift")
        check(result["wrong_grasp"] == result["lift"][other]["grasp_lift"], name)
        rows.append(dict(seed=seed, target=c, target_touched=target["touched"],
                         bilateral_contact=target["pinched"], target_grasp_lift=target["grasp_lift"],
                         wrong_grasp=result["wrong_grasp"], success=result["success"],
                         wrong_on_plate=result["wrong_on_plate"], target_max_rise_mm=target["peak_rise_mm"],
                         nearest_tcp_mm=result["min_tcp_target_distance_mm"],
                         final_plate_mm=result["target_final_xy_distance_mm"],
                         gripper_clips=result["gripper_clipped_steps"], joint_clips=result["joint_clipped_steps"],
                         median_policy_ms=result["median_policy_ms"]))
    check(len(rows) == 2 * len(initial), "paired episodes")
    with (folder / "episodes.csv").open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    audit_result = {"trace_verified": True, "episodes": len(rows), "steps": 168*len(rows),
                    "queries": len(latency), "median_roundtrip_ms": round(statistics.median(latency)*1000),
                    "totals": {k: sum(row[k] for row in rows) for k in
                               ("target_touched", "bilateral_contact", "target_grasp_lift", "wrong_grasp",
                                "success", "wrong_on_plate", "gripper_clips", "joint_clips")}}
    (folder / "audit.json").write_text(json.dumps(audit_result, indent=2)+"\n", encoding="utf-8")
    print(json.dumps(audit_result))


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("folder", type=Path)
    audit(parser.parse_args().folder)
