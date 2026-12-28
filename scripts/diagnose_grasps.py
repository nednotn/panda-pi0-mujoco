"""Summarize measured positions when commanded opening first drops to 50% or below."""
import argparse
import csv
import json
import math
from pathlib import Path
import statistics


def read(path):
    return json.loads(path.read_text(encoding="utf-8"))


def mm(xy):
    return [round(v * 1000, 2) for v in xy[:2]]


def describe(rows):
    closed = [r for r in rows if r["close_step"] is not None]
    def diameter(x, y):
        return round(max(math.hypot(a[x]-b[x], a[y]-b[y]) for a in closed for b in closed), 2)

    return {"trials": len(rows), "closed": len(closed),
            "closer_to_target_than_other": sum(r['target_error_mm'] < r['other_distance_mm'] for r in closed),
            "median_target_error_mm": statistics.median(r["target_error_mm"] for r in closed) if closed else None,
            "tcp_xy_diameter_mm": diameter("tcp_x_mm", "tcp_y_mm") if closed else None,
            "target_xy_diameter_mm": diameter("target_x_mm", "target_y_mm") if closed else None}


def analyze(folder):
    summary = read(folder / "summary.json")
    protocol = read(folder / "protocol.json")
    if len(summary["trials"]) != len(protocol["trials"]):
        raise ValueError("Run is incomplete")
    rows = []
    for trial in summary["trials"]:
        d = folder / trial["id"]
        trace = read(d / "trace.json")
        initial = read(d / "initial.json")
        if len(trace) != 168 or initial["state"][-1] <= 0.5:
            raise ValueError("Invalid start or episode length")
        target = trial["target_color"]
        other = "blue" if target == "red" else "red"
        t = initial["cubes"][target][:2]
        o = initial["cubes"][other][:2]
        k = next((k for k,r in enumerate(trace, 1) if r["ctrl"][-1] <= 0.5*255), None)
        tx, ty = mm(t)
        p = trace[k-1]["tcp"] if k else None
        x, y = mm(p) if p else (None, None)
        rows.append(dict(seed=trial["scene_seed"], target=target, close_step=k,
                         target_x_mm=tx, target_y_mm=ty, tcp_x_mm=x, tcp_y_mm=y,
                         tcp_z_mm=round(1000*p[2], 2) if p else None,
                         target_error_mm=round(1000*math.dist(p[:2], t), 2) if p else None,
                         other_distance_mm=round(1000*math.dist(p[:2], o), 2) if p else None,
                         touched=trial["lift"][target]["touched"],
                         touched_other=trial["lift"][other]["touched"],
                         lifted=trial["lift"][target]["grasp_lift"], placed=trial["success"]))
    result = {"measurement": "End of first step with commanded opening <= 0.5, 1-based, XY distances to initial centers",
              "all": describe(rows), "by_color": {c:describe([r for r in rows if r["target"] == c])
                                                  for c in ("red","blue")},
              "touched_other": sum(r["touched_other"] for r in rows)}
    with (folder / "closure.csv").open("w", encoding="utf-8", newline="") as out:
        w = csv.DictWriter(out, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)
    (folder / "closure.json").write_text(json.dumps(result, indent=2)+"\n", encoding="utf-8")
    print(json.dumps(result))


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("folder", type=Path)
    analyze(parser.parse_args().folder)
