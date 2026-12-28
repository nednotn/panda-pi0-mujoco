"""Run a released Panda pi0 adapter without access to the training workspace."""
import argparse
import hashlib
import json
import os
from pathlib import Path
import sys

import numpy as np

ADAPTERS = {
    6000: "8f368c69e60dc3333552f956ba255c69059d3804b05120db5f2965b96a061f07",
    9000: "f54d75730b935ad75d4947cfe199f09957c7314434f289da24de1ff2ae66a9f5",
}
STATS = "5cd24aa23c6effea7c0d4ee30736ff755a01000591a8550244ab41daac2e8c2b"
BASE_META = "53becee9a3ae880c6973f1ca3336bde9b58c5183336266f85b89160cdc18837d"


def check_release(path):
    meta = json.loads((path / "checkpoint.json").read_bytes())
    step = meta["step"]
    cfg = meta["config"]
    if (step not in ADAPTERS or cfg["model"] != "pi0_base" or cfg["group_width"] != 2
            or cfg["stats"] != STATS or cfg["base_meta"] != BASE_META
            or meta["sha256"]["adapters.npz"] != ADAPTERS[step]):
        raise ValueError("Not a supported Panda pi0 release")
    for name, expected in [("adapters.npz", ADAPTERS[step]), ("stats.json", STATS)]:
        with (path / name).open("rb") as f:
            checksum = hashlib.sha256()
            for chunk in iter(lambda: f.read(1024 * 1024), b""):
                checksum.update(chunk)
            if checksum.hexdigest() != expected:
                raise ValueError(f"Invalid checksum for {name}")
    return meta


def observation(path):
    with np.load(path, allow_pickle=False) as z:
        front, wrist, state = z["front"], z["wrist"], z["state"]
    for image in (front, wrist):
        if image.shape != (256, 256, 3) or image.dtype != np.uint8:
            raise ValueError("Expected one uint8 RGB image [256,256,3] per camera")
    if state.shape != (8,) or state.dtype.kind != "f" or not np.isfinite(state).all():
        raise ValueError("Expected 8 finite floating-point state values")
    return np.stack([front, wrist]), state.astype(np.float32)


def rollout(predict, args, task):
    sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "simulation"))
    from pi0_mujoco_grasp.environment import PandaGraspEnv
    from PIL import Image
    env = PandaGraspEnv()
    frames, executed = [], []
    try:
        env.get_camera_images()
        env.reset(randomize=True, seed=args.scene, swap_positions=args.swap)
        for i in range(0, 168, 10):
            obs = env.get_observation()
            rgb = np.stack([obs["observation.images." + c] for c in ("front", "wrist")])
            block, _ = predict(rgb, obs["observation.state"], task, args.seed + i)
            for a in block[:min(10, 168 - i)]:
                env.apply_action(a)
                executed.append(a)
                if args.gif and len(executed) % 2 == 0:
                    frames.append(Image.fromarray(env.get_camera_images()["front"].copy()))
        print("Final target on plate:", bool(env.check_success(args.color)))
        if args.gif:
            frames[0].save(args.gif, save_all=True, append_images=frames[1:], duration=130, loop=0)
        return np.stack(executed)
    finally:
        env.close()


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--checkpoint", type=Path, required=True, help="Unpacked release directory")
    ap.add_argument("--base", type=Path, help="Local pi0_base/params directory (default: OpenPI download)")
    ap.add_argument("--color", choices=["red", "blue"], default="red")
    ap.add_argument("--seed", type=int, default=42, help="Action noise seed")
    ap.add_argument("--output", type=Path, default=Path("actions.npy"))
    modes = ap.add_mutually_exclusive_group(required=True)
    modes.add_argument("--check-only", action="store_true", help="Offline file integrity check")
    modes.add_argument("--smoke", action="store_true", help="One prediction on synthetic observations")
    modes.add_argument("--input", type=Path, help="NPZ containing front, wrist, state")
    modes.add_argument("--simulate", action="store_true", help="Run 168 steps in the bundled MuJoCo scene")
    ap.add_argument("--scene", type=int, default=100)
    ap.add_argument("--swap", action="store_true")
    ap.add_argument("--gif", type=Path)
    args = ap.parse_args()
    if (args.gif or args.swap) and not args.simulate:
        ap.error("--gif and --swap require --simulate")
    path = args.checkpoint.resolve()
    meta = check_release(path)
    print("Verified Panda adapter", meta["step"], flush=True)
    if args.check_only:
        return
    if args.input:
        rgb, state = observation(args.input)
    elif args.smoke:
        rgb = np.zeros((2, 256, 256, 3), dtype=np.uint8)
        state = np.array(json.loads((path / "stats.json").read_bytes())["state"]["mean"], np.float32)
    os.environ.setdefault("XLA_PYTHON_CLIENT_PREALLOCATE", "false")
    from raw10k_eval_policy import init
    if args.base:
        base = args.base.expanduser().resolve()
    else:
        from openpi.shared import download
        base = download.maybe_download("gs://openpi-assets/checkpoints/pi0_base") / "params"
    if not (base / "_METADATA").is_file():
        ap.error("--base must point to the pi0_base/params directory containing _METADATA")
    predict, _ = init(release=(path, meta), base=base)
    task = f"Pick up the {args.color} cube and place it on the plate."
    if args.simulate:
        actions = rollout(predict, args, task)
    else:
        actions, _ = predict(rgb, state, task, args.seed)
    if actions.shape != (168 if args.simulate else 50, 8) or not np.isfinite(actions).all():
        raise RuntimeError("Invalid model output")
    with args.output.open("wb") as f:
        np.save(f, actions, allow_pickle=False)
    print("Saved", args.output, actions.shape, "finite", flush=True)


if __name__ == "__main__":
    main()
