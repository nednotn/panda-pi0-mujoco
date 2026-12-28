"""Panda G3 RAM staging: training split RGB only, no new vision feature files."""
from concurrent.futures import ThreadPoolExecutor, as_completed
import io, sys, shutil, os, time
from pathlib import Path
import numpy as np
from PIL import Image
from prepare_pi0_g1 import ROOT, digest, read, save, resize, norm, denorm, batch_window

SRC = ROOT / "datasets/panda_paired100_v1"
MAN = SRC / "manifest.json"
MAN_SHA = "2203fea0562991b5ee13dc0d7b02675612d40cefb8ef189aa32f0161e04f486e"
COLORS = ("red", "blue")
SHAPE = (320, 168, 2, 224, 224, 3)


def manifest():
    data = read(MAN)
    check = read(SRC / "checks.json")
    assert digest(MAN) == check["manifest_sha256"] == MAN_SHA and check["passed"]
    assert data["source"] == "raw_dataset4" and data["fps"] == 15 and data["frames_per_episode"] == 168
    assert data["cameras"] == {"front": "observation.images.camera1", "wrist": "observation.images.camera2"}
    splits = data["splits"]
    assert sorted(sum(splits.values(), [])) == list(range(100))
    for name, n in [("train", 80), ("val", 10), ("test", 10)]:
        rows = data["episodes"][name]
        assert len(splits[name]) == n and len(rows) == 4 * n == check["splits"][name]["episodes"]
        assert [(r["index"], r["seed"], r["layout"], r["color"]) for r in rows] == [
            (i, x, y, z)
            for i, (x, y, z) in enumerate(
                (x, y, z) for x in splits[name] for y in ("normal", "swapped") for z in COLORS
            )
        ]
    return data


def field(tb, k):
    return np.asarray(tb[k].to_pylist())


def stage(cache):
    import pyarrow.parquet as pq

    data = manifest()
    print("SPLITS_OK 320/40/40 source raw_dataset4", flush=True)
    rows = data["episodes"]["train"]
    assert (
        cache.parent == Path("/dev/shm")
        and cache.name.startswith("pi0_g3_")
        and cache.stat().st_uid == os.getuid()
    )
    assert shutil.disk_usage(cache).free > np.prod(SHAPE) + 2**34
    train = SRC / "train"
    imgs = np.lib.format.open_memmap(cache / "rgb.npy", mode="w+", dtype="uint8", shape=SHAPE)
    state = np.empty((320, 168, 8), np.float32)
    action = np.empty_like(state)
    tasks = pq.read_table(train / "meta/tasks.parquet").to_pydict()
    print("TASKS", tasks, flush=True)
    labels = next(v for k, v in tasks.items() if k != "task_index" and isinstance(v[0], str))
    taskids = dict(zip(labels, tasks["task_index"]))
    files = sorted((train / "data").glob("chunk-*/*.parquet"))
    assert files
    print("RAM_CACHE_LOADING", len(files), "shards", flush=True)

    def load(f):
        tab = pq.read_table(io.BytesIO(f.read_bytes()), use_threads=False)
        ep = field(tab, "episode_index").astype(int)
        fr = field(tab, "frame_index").astype(int)
        assert len(ep) % 168 == 0
        indices = ep[::168]
        assert np.all((indices >= 0) & (indices < 320)) and np.array_equal(ep, np.repeat(indices, 168))
        assert np.array_equal(fr, np.tile(np.arange(168), len(indices)))
        assert np.array_equal(field(tab, "index"), ep * 168 + fr)
        tids = field(tab, "task_index")
        for j, e in enumerate(indices):
            r = rows[e]
            task = f"Pick up the {r['color']} cube and place it on the plate."
            assert np.all(tids[j * 168 : j * 168 + 168] == taskids[task])
        for key, dest in [("observation.state", state), ("action", action)]:
            x = field(tab, key).astype(np.float32).reshape(-1, 168, 8)
            assert np.isfinite(x).all() and x[..., 7].min() >= -1e-4 and x[..., 7].max() <= 1.0001
            dest[indices] = x
        for c, k in enumerate(("front", "wrist")):
            col = tab[data["cameras"][k]]
            for j, (e, i) in enumerate(zip(ep, fr)):
                with Image.open(io.BytesIO(col[j].as_py()["bytes"])) as im:
                    assert im.size == (256, 256) and im.mode == "RGB"
                    imgs[e, i, c] = np.asarray(im.resize((224, 224), Image.Resampling.BILINEAR))
        return indices.tolist()

    completed = []
    with ThreadPoolExecutor(5) as pool:
        pending = [pool.submit(load, f) for f in files]
        for job in as_completed(pending):
            completed += job.result()
            print("RAM_RGB", len(completed), "/320", time.strftime("%T"), flush=True)
    assert sorted(completed) == list(range(320))
    imgs.flush()
    stats = {}
    for k, x in (("state", state), ("action", action)):
        stats[k] = dict(
            mean=x.astype(float).mean((0, 1)).tolist(),
            std=np.maximum(x.astype(float).std((0, 1)), 1e-6).tolist(),
        )
        np.testing.assert_allclose(denorm(norm(x, stats, k), stats, k), x, atol=1e-6)
    sn, an = norm(state, stats, "state"), norm(action, stats, "action")
    for ep in range(320):
        st, y, valid = batch_window(sn, an, ep, 167)
        assert valid.sum() == 1 and not y[1:].any() and np.array_equal(y[0, :8], an[ep, 167])
    np.savez(cache / "signals.npz", state=sn, action=an)
    save(cache / "stats.json", stats)
    save(
        cache / "ready.json",
        dict(
            manifest=MAN_SHA,
            episodes=320,
            frames=53760,
            stats=digest(cache / "stats.json"),
            signals=digest(cache / "signals.npz"),
            rgb_bytes=imgs.nbytes,
        ),
    )
    print("RAM_READY", imgs.shape, imgs.nbytes, flush=True)


if __name__ == "__main__":
    stage(Path(sys.argv[1]))
