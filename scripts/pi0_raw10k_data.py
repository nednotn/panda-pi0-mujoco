"""Stage only the original raw_dataset train split and retain G3 normalization."""
from concurrent.futures import ThreadPoolExecutor, as_completed
import io, sys, shutil, os, time
from pathlib import Path
import numpy as np
from PIL import Image
from prepare_pi0_g1 import ROOT, digest, read, save, resize, norm, denorm, batch_window

SRC = ROOT / "datasets/panda_lerobot_v3"
MAN = SRC / "manifest.json"
MAN_SHA = "f6c8faaf2040ea0db0e819af14448eb5f71e007d2e3f3e380a521be01c30f6e3"
COLORS = ("red", "blue")
SHAPE = (128, 168, 2, 224, 224, 3)


PARENT=ROOT/'outputs/panda_pi0_g3/checkpoints/025000'
STATS_SHA='5cd24aa23c6effea7c0d4ee30736ff755a01000591a8550244ab41daac2e8c2b'

def manifest():
    data=read(MAN)
    assert digest(MAN)==MAN_SHA and data['fps']==15 and data['frames']==168
    assert data['cameras']=={'front':'observation.images.camera1','wrist':'observation.images.camera2'}
    assert len(set(sum(data['splits'].values(),[])))==80 and data['split_seed']==42
    assert len(data['files'])==160
    data.update(source='raw_dataset',episodes={})
    for split,n in [('train',64),('val',8),('test',8)]:
        ids=data['splits'][split]
        assert len(ids)==n
        info=read(SRC/split/'meta/info.json')
        assert info['total_episodes']==2*n and info['total_frames']==336*n and info['fps']==15
        rows=[]
        for s in ids:
            for c in COLORS:
                path,h=data['files'][f'{s}/{c}']
                assert path==f'seed_{s:06d}/{c}.npz'
                rows.append(dict(index=len(rows),seed=s,color=c,path=path,sha256=h))
        data['episodes'][split]=rows
    return data


def field(tb, k):
    return np.asarray(tb[k].to_pylist())


def stage(cache):
    import pyarrow.parquet as pq

    data = manifest()
    print("SPLITS_OK 128/16/16 source raw_dataset", flush=True)
    rows = data["episodes"]["train"]
    assert (
        cache.parent == Path("/dev/shm")
        and cache.name.startswith("pi0_raw10k_")
        and cache.stat().st_uid == os.getuid()
    )
    assert shutil.disk_usage(cache).free > np.prod(SHAPE) + 2**34
    train = SRC / "train"
    imgs = np.lib.format.open_memmap(cache / "rgb.npy", mode="w+", dtype="uint8", shape=SHAPE)
    state = np.empty((128, 168, 8), np.float32)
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
        assert np.all((indices >= 0) & (indices < 128)) and np.array_equal(ep, np.repeat(indices, 168))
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
            print("RAM_RGB", len(completed), "/128", time.strftime("%T"), flush=True)
    assert sorted(completed) == list(range(128))
    imgs.flush()
    assert digest(PARENT/'stats.json')==STATS_SHA
    stats=read(PARENT/'stats.json')
    for k,x in (('state',state),('action',action)):
        np.testing.assert_allclose(denorm(norm(x,stats,k),stats,k),x,atol=1e-6)
    for e in (0,1,64,127):
        raw=ROOT/'datasets/raw_dataset'/rows[e]['path']
        blob=raw.read_bytes()
        import hashlib
        assert hashlib.sha256(blob).hexdigest()==rows[e]['sha256']
        with np.load(io.BytesIO(blob),allow_pickle=False) as z:
            assert z['success'].item() and int(z['seed'])==rows[e]['seed'] and z['target_color'].item()==rows[e]['color']
            assert np.array_equal(z['state'],state[e]) and np.array_equal(z['action'],action[e])
            for camera,key in enumerate(('front','wrist')):
                arr=z[key]
                for t in (0,51,118,167):
                    np.testing.assert_array_equal(imgs[e,t,camera],resize(arr[t]))
    print('NPZ_ALIGNMENT_OK 4 episodes / 32 images; using G3 stats')
    sn, an = norm(state, stats, "state"), norm(action, stats, "action")
    for ep in range(128):
        st, y, valid = batch_window(sn, an, ep, 167)
        assert valid.sum() == 1 and not y[1:].any() and np.array_equal(y[0, :8], an[ep, 167])
    np.savez(cache / "signals.npz", state=sn, action=an)
    shutil.copyfile(PARENT/'stats.json',cache/'stats.json')
    save(
        cache / "ready.json",
        dict(
            manifest=MAN_SHA,
            episodes=128,
            frames=21504,
            stats=digest(cache / "stats.json"),
            signals=digest(cache / "signals.npz"),
            rgb_bytes=imgs.nbytes,
        ),
    )
    print("RAM_READY", imgs.shape, imgs.nbytes, flush=True)


if __name__ == "__main__":
    stage(Path(sys.argv[1]))
