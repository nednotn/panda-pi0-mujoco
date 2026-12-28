"""Continue G3-025000 on raw_dataset for 10k new updates with a fresh optimizer."""
import argparse, fcntl, sys, shutil, tempfile, os, json, time, gc, math
from pathlib import Path
from concurrent.futures import ThreadPoolExecutor
import numpy as np
import jax, jax.numpy as jnp
import optax
import flax.nnx as nnx
from flax.traverse_util import flatten_dict
from openpi.models import model, tokenizer
from pi0_g1_core import CFG, LAYERS, SUFFIX, BF, Engine, loss8
from prepare_pi0_g1 import (
    BASE,
    ROOT,
    DATA as G1_DATA,
    SHA as G1_SHA,
    norm,
    batch_window,
    digest,
    read,
    save,
)
from pi0_raw10k_data import manifest, MAN_SHA, MAN, SRC, SHAPE, COLORS, PARENT, STATS_SHA
from train_pi0_g1 import store_tree, load_tree, module_norms
from g1_eval_policy import encode
from encode_pi0_g1 import gpu

OUT = ROOT / "outputs/panda_pi0_g3_raw10k"
SETUP = ROOT / "outputs/raw10k_setup"
SAVES = tuple(range(1000, 10001, 1000))
lr = optax.warmup_cosine_decay_schedule(
    init_value=1.0e-6, peak_value=1.0e-5, warmup_steps=250, decay_steps=10000, end_value=1.0e-6
)
tx = optax.chain(optax.clip_by_global_norm(1.0), optax.adamw(lr, weight_decay=1e-4))


def apply(p, o, g):
    updates, new_o = tx.update(g, o, p)
    return optax.apply_updates(p, updates), new_o, optax.global_norm(g)


update = jax.jit(apply, donate_argnums=(0, 1))
measure = jax.jit(module_norms)
initialize = jax.jit(tx.init)


def checkpoint(step, p, opt, config):
    root = OUT / "checkpoints"
    root.mkdir(exist_ok=True)
    target = root / f"{step:06d}"
    assert not target.exists()
    with tempfile.TemporaryDirectory(dir=root, prefix=".partial-") as tmp:
        f = Path(tmp)
        hashes = {k: store_tree(f / k, v) for k, v in [("adapters.npz", p), ("adam.npz", opt)]}
        shutil.copy2(OUT / "stats.json", f / "stats.json")
        save(f / "checkpoint.json", dict(step=step, config=config, sha256=hashes, verified=True))
        f.rename(target)
    link = root / ".last.tmp"
    if link.is_symlink():
        link.unlink()
    link.symlink_to(target.name)
    link.replace(root / "last")
    print("CHECKPOINT_VERIFIED", step, target, flush=True)
    return target


def log(**data):
    row = json.dumps(data, allow_nan=False)
    with (OUT / "metrics.jsonl").open("a") as f:
        f.write(row + "\n")
    print(row, flush=True)


def prepare_layers(restored):
    with jax.default_device(jax.devices("cpu")[0]):
        abstract = nnx.eval_shape(CFG.create, jax.random.key(0))
        flat = flatten_dict(nnx.state(abstract).to_pure_dict())
    w = flatten_dict(restored)
    assert all(k in flat and v.shape == flat[k].shape for k, v in w.items())
    missing = sorted(set(flat) - set(w))
    assert len(missing) == 20 and all("lora" in k[-1] and k[:3] == LAYERS for k in missing)
    rng = np.random.default_rng(42)
    # Both factors use the normal(0.01) initialization of the OpenPI LoRA config.
    adapters = {
        k[3:]: rng.standard_normal(flat[k].shape, dtype=np.float32) * np.float32(0.01) for k in missing
    }
    assert sum(a.size for a in adapters.values()) == 49987584
    layers = {k[3:]: np.asarray(x, BF) for k, x in w.items() if k[:3] == LAYERS}
    fixed = w["PaliGemma", "llm", "final_norm_1", "scale"].astype(BF)
    train = {k: restored[k] for k in (*SUFFIX, "action_out_proj")}
    train = jax.tree.map(lambda x: np.array(x, dtype=np.float32), train)
    del restored, w, abstract
    gc.collect()
    return layers, fixed, train, adapters


def group_init(width, restored):
    assert 18 % width == 0
    layers, fixed, train, ad = prepare_layers(restored)

    def chunks(obj):
        return tuple(
            {k: np.ascontiguousarray(a[i : i + width]) for k, a in obj.items()} for i in range(0, 18, width)
        )

    return (
        chunks(layers),
        fixed,
        dict(suffix={k: train[k] for k in SUFFIX}, out=train["action_out_proj"], lora=chunks(ad)),
    )


class Online(Engine):
    def __init__(self, dev, width, resident):
        self.dev = dev
        print("RESTORING", BASE, flush=True)
        with jax.default_device(jax.devices("cpu")[0]):
            restored = model.restore_params(BASE, restore_type=np.ndarray)
        assert sum(x.size for x in jax.tree.leaves(restored)) == 3238048528
        assert all(np.isfinite(a).all() for a in jax.tree.leaves(restored))
        self.host, self.scale, self.initial = group_init(width, restored)
        llm = restored["PaliGemma"]["llm"]
        vocab = llm["embedder"]["input_embedding"]
        tok = tokenizer.PaligemmaTokenizer(48)
        prompts = [f"Pick up the {c} cube and place it on the plate." for c in COLORS]
        ids, self.mask = map(np.stack, zip(*(tok.tokenize(t) for t in prompts)))
        self.text = (vocab[ids].astype(BF) * BF(np.sqrt(2048))).astype(BF)
        with np.load(G1_DATA / "prompts.npz") as z:
            assert np.array_equal(ids, z["tokens"]) and np.array_equal(self.mask, z["mask"])
            assert np.array_equal(self.text, z["embedding"].view(BF))
        self.vision = jax.device_put(restored["PaliGemma"]["img"], dev)
        self.scale = jax.device_put(self.scale, dev)
        self.resident = [jax.device_put(b, dev) for b in self.host[:resident]]
        print(
            "PARAMS_READY", sum(x.size for x in jax.tree.leaves(self.initial)), "resident groups", resident
        )
        del restored
        gc.collect()

    def visual(self, rgb):
        assert rgb.shape == (4, 2, 224, 224, 3) and rgb.dtype == np.uint8
        return encode(self.vision, jax.device_put(rgb.reshape(8, 224, 224, 3), self.dev)).reshape(
            4, 2, 256, 2048
        )

    def example(self, img, c, state, y, valid, rng):
        noise = rng.standard_normal(y.shape, dtype=np.float32)
        t = np.float32(rng.beta(1.5, 1) * 0.999 + 0.001)
        xt = t * noise + (1 - t) * y
        return (
            img[None],
            self.text[c : c + 1],
            self.mask[c : c + 1],
            state[None],
            xt[None],
            np.array([t]),
            valid[None],
        ), (noise - y)[None]


class Windows:
    def __init__(self, engine, cache, entries):
        self.engine = engine
        self.entries = entries
        r = read(cache / "ready.json")
        assert (
            r["manifest"] == MAN_SHA
            and r["signals"] == digest(cache / "signals.npz")
            and r["stats"] == digest(cache / "stats.json")
        )
        with np.load(cache / "signals.npz") as z:
            self.s = z["state"]
            self.a = z["action"]
        self.stats = read(cache / "stats.json")
        self.rgb = np.load(cache / "rgb.npy", mmap_mode="r")
        assert self.rgb.shape == SHAPE and self.rgb.dtype == np.uint8
        self.colors = [COLORS.index(e["color"]) for e in self.entries]

    def sample(self, step):
        rng = np.random.default_rng([42, step])
        ep, ts = np.divmod(rng.integers(0, 21504, size=4), 168)
        images = self.engine.visual(self.rgb[ep, ts])
        return [
            self.engine.example(images[j], self.colors[e], *batch_window(self.s, self.a, e, t), rng)
            for j, (e, t) in enumerate(zip(ep, ts))
        ]

    def check(self, p):
        # A direct, independent NPZ read must give the same first real batch.
        from prepare_pi0_g1 import resize
        idx=[0,51,118,167]
        raw=ROOT/'datasets/raw_dataset'/self.entries[0]['path']
        with np.load(raw,allow_pickle=False) as z:
            rgb=np.stack([z[k][idx] for k in ('front','wrist')],axis=1)
            ref_rgb=np.stack([np.stack([resize(x) for x in pair]) for pair in rgb])
            np.testing.assert_array_equal(norm(z['state'],self.stats,'state'),self.s[0])
            np.testing.assert_array_equal(norm(z['action'],self.stats,'action'),self.a[0])
        np.testing.assert_array_equal(self.rgb[0,idx],ref_rgb)
        now=self.engine.visual(self.rgb[0,idx])
        ref=self.engine.visual(ref_rgb[::-1].copy())[::-1]
        diff=np.asarray(now,np.float32)-np.asarray(ref,np.float32)
        rel=float(np.linalg.norm(diff)/np.linalg.norm(np.asarray(ref,np.float32)))
        assert np.isfinite(rel) and rel < .02

        def forward(arr):
            rng = np.random.default_rng(42)
            examples = [
                self.engine.example(arr[j], self.colors[0], *batch_window(self.s, self.a, 0, t), rng)
                for j, t in enumerate(idx)
            ]
            return np.asarray(jax.device_get(self.engine.run(p, examples, train=False)))

        pred = forward(now)
        old = forward(ref)
        delta = float(np.abs(pred - old).max())
        np.testing.assert_allclose(pred, old, atol=0.04, rtol=0.04)
        assert np.isfinite(pred).all()
        print("SCHEME_C_PASS RGB exact, feature relative L2", rel, "velocity max_abs", delta)
        save(
            SETUP / "equivalence.json",
            dict(indices=idx, relative_l2=rel, velocity_max_abs=delta, passed=True),
        )


def validation_set(stats, rows):
    """One fixed window per validation trajectory, no test observations loaded."""
    import io
    import pyarrow.parquet as pq
    from PIL import Image

    result = {}
    task_table=pq.read_table(SRC/'val/meta/tasks.parquet').to_pydict()
    labels=next(v for k,v in task_table.items() if k!='task_index' and isinstance(v[0],str))
    task_ids=dict(zip(labels,task_table['task_index']))
    for path in sorted((SRC / "val/data").glob("chunk-*/*.parquet")):
        tab = pq.read_table(io.BytesIO(path.read_bytes()), use_threads=False)
        ids = np.array(tab["episode_index"].to_pylist())
        s = norm(
            np.array(tab["observation.state"].to_pylist(), np.float32).reshape(-1, 168, 8), stats, "state"
        )
        a = norm(np.array(tab["action"].to_pylist(), np.float32).reshape(-1, 168, 8), stats, "action")
        for j, e in enumerate(ids[::168]):
            assert np.all(ids[168 * j : 168 * j + 168] == e)
            label=f"Pick up the {rows[int(e)]['color']} cube and place it on the plate."
            assert np.all(np.array(tab['task_index'].to_pylist())[168*j:168*j+168]==task_ids[label])
            t = int(np.random.default_rng([42, int(e) // 2]).integers(0, 168))
            rgb = []
            for k in ("observation.images.camera1", "observation.images.camera2"):
                with Image.open(io.BytesIO(tab[k][j * 168 + t].as_py()["bytes"])) as im:
                    rgb.append(np.asarray(im.resize((224, 224), Image.Resampling.BILINEAR)))
            result[int(e)] = (np.stack(rgb), COLORS.index(rows[e]["color"]), *batch_window(s, a, j, t))
    return [result[i] for i in range(16)]


def validate(engine, p, valset):
    rng = np.random.default_rng(42)
    losses = []
    for j in range(0, len(valset), 4):
        rows = valset[j : j + 4]
        imgs = engine.visual(np.stack([r[0] for r in rows]))
        examples = [engine.example(imgs[k], *r[1:], rng) for k, r in enumerate(rows)]
        predictions = engine.run(p, examples, train=False)
        for y, (inp, v) in zip(predictions, examples):
            losses.append(float(loss8(y, v, inp[-1])))
    result = float(np.mean(losses))
    assert np.isfinite(result)
    return result


def run(args):
    assert os.environ["G1_INDEX"] in ("1","3","4","5","6","7")
    dev = gpu()
    data = manifest()
    entries = data["episodes"]["train"]
    cache = args.cache.resolve(strict=True)
    assert (
        cache.parent == Path("/dev/shm")
        and cache.name.startswith("pi0_raw10k_")
        and cache.stat().st_uid == os.getuid()
    )
    if not args.resume and OUT.exists():
        raise FileExistsError(OUT)
    if args.resume and not (OUT / "checkpoints/last").is_dir():
        raise RuntimeError("Missing last")
    print("START G3_RAW10K", time.strftime("%F %T"), args)
    parent=read(PARENT/'checkpoint.json')
    base_cfg=parent['config']
    parent_sha='03803282b7e8ed6b9e613e0fa1a890e4018e2fe62a969af40b994aa943c836ab'
    assert parent['verified'] and parent['step']==25000 and base_cfg['name']=='pi0_g3'
    assert parent['sha256']['adapters.npz']==parent_sha==digest(PARENT/'adapters.npz')
    assert digest(PARENT/'stats.json')==STATS_SHA==base_cfg['stats']
    assert args.width==base_cfg['group_width']==2 and base_cfg['base_meta']==digest(BASE/'_METADATA')
    assert str(BASE)==base_cfg['base'] and base_cfg['chunk']==50 and base_cfg['action']=='absolute'
    print('PARENT_VERIFIED',PARENT,parent_sha,flush=True)
    engine = Online(dev, args.width, args.resident)
    if not args.resume:
        cpu=jax.devices('cpu')[0]
        weights=load_tree(PARENT/'adapters.npz',engine.initial,cpu)
        engine.initial=jax.tree.map(lambda x: np.array(x,copy=True),weights)
        del weights
        print('PARENT_LOADED LoRA and projections',parent_sha,'optimizer reset',flush=True)
    p = jax.device_put(engine.initial, dev)
    opt = initialize(p)
    print("ENGINE_READY waiting for staged CPU RGB", dev.memory_stats())
    while not (cache / "ready.json").exists():
        if (SETUP / "data.failed").exists():
            raise RuntimeError("RGB loader failed: see data.log")
        time.sleep(4)
    assert digest(cache/"stats.json")==STATS_SHA
    windows = Windows(engine, cache, entries)
    windows.check(p)
    run = dict(
        name="pi0_g3_raw10k", source="raw_dataset", parent=str(PARENT), parent_step=25000,
        parent_adapters_sha256=parent_sha, normalization="G3 checkpoint 025000", optimizer_reset=True,
        initial_lr=1e-6,
        seed=42,
        base=str(BASE),
        dataset_sha256=MAN_SHA,
        frames=21504,
        episodes=128,
        validation_episodes=16,
        test_episodes=16,
        model="pi0_base",
        language="gemma_2b_lora",
        expert="gemma_300m_lora",
        frozen="vision+embedding+base transformer",
        visual="uint8 224x224 CPU RAM, frozen online SigLIP BF16",
        augmentation=False,
        action="absolute",
        state="full",
        dimension=8,
        model_dim=32,
        mask_tail=True,
        mask_dimensions=True,
        chunk=50,
        batch_size=4,
        micro_batch=1,
        grad_accum=4,
        steps=10000,
        lr=1e-5,
        final_lr=1e-6,
        warmup=250,
        clip=1.0,
        weight_decay=1.0e-4,
        schedule="cosine",
        checkpoints=list(SAVES),
        group_width=args.width,
        stats=digest(cache / "stats.json"),
        base_meta=digest(BASE / "_METADATA"),
    )
    step0 = 0
    if args.resume:
        assert read(OUT / "run.json") == run and digest(OUT / "stats.json") == run["stats"]
        ck = (OUT / "checkpoints/last").resolve(strict=True)
        meta = read(ck / "checkpoint.json")
        assert meta["config"] == run and meta["verified"]
        for fname, h in meta["sha256"].items():
            assert digest(ck / fname) == h
        p = load_tree(ck / "adapters.npz", p, dev)
        opt = load_tree(ck / "adam.npz", opt, dev)
        step0 = meta["step"]
    print("RAW10K_TRAIN", run, flush=True)
    print("OPT_READY", dev.memory_stats(), flush=True)
    valset=validation_set(windows.stats,data['episodes']['val'])
    if not args.resume:
        score0=validate(engine,p,valset)
        print("PARENT_VAL_LOSS",score0,"windows",len(valset),flush=True)
        save(SETUP/'parent_validation.json',dict(step=0,val_loss=score0,windows=len(valset)))
    began = time.monotonic()
    total = 0.0
    count = 0
    for step in range(step0 + 1, 10001):
        examples = windows.sample(step)
        loss, gr = engine.run(p, examples)
        if not math.isfinite(loss):
            raise ValueError("Loss is not finite")
        if step == step0 + 1:
            by_module = {k: float(v) for k, v in measure(gr).items()}
            assert all(np.isfinite(v) and v > 0 for v in by_module.values()), by_module
            print("BACKWARD_OK", step, loss, by_module, flush=True)
        p, opt, gn = update(p, opt, gr)
        del gr
        grad = float(gn)
        assert math.isfinite(grad) and grad > 0, grad
        if step == 1:
            # More than a dry run: retain this first update only after every group changed.
            changes = {}
            for path, v in jax.tree_util.tree_leaves_with_path(p):
                old = engine.initial
                for part in path:
                    old = old[part.key if hasattr(part, "key") else part.idx]
                a = np.asarray(v)
                if not np.isfinite(a).all():
                    raise ValueError("bad updated parameter")
                changes[str(path)] = bool(np.any(a != old))
            assert all(changes.values()), [k for k, v in changes.items() if not v]
            OUT.mkdir(exist_ok=False)
            save(OUT / "run.json", run)
            shutil.copyfile(MAN,OUT / "manifest.json")
            save(OUT / "episodes.json",data["episodes"])
            shutil.copyfile(cache / "stats.json", OUT / "stats.json")
            shutil.copyfile(SETUP / "equivalence.json", OUT / "equivalence.json")
            shutil.copyfile(SETUP / "parent_validation.json", OUT / "parent_validation.json")
            save(
                OUT / "first_update.json",
                dict(
                    module_grads=by_module,
                    updated_arrays=len(changes),
                    gpu=os.environ["G1_INDEX"],
                    uuid=os.environ["CUDA_VISIBLE_DEVICES"],
                    gpu_stats=dev.memory_stats(),
                    trainable=sum(a.size for a in jax.tree.leaves(p)),
                    resident_groups=args.resident,
                ),
            )
        total += loss
        count += 1
        if step in (step0 + 1, 2, 5, 10) or step % 20 == 0:
            info = dev.memory_stats()
            log(
                step=step,
                train_loss=total / count,
                mean_over=count,
                grad_norm=grad,
                lr=float(lr(step - 1)),
                elapsed_s=round(time.monotonic() - began, 1),
                peak_mib=round(info["peak_bytes_in_use"] / 2**20, 1),
                pool_mib=round(info.get("peak_pool_bytes", 0) / 2**20, 1),
                time=time.strftime("%F %T"),
            )
            count = 0
            total = 0.0

        if step == step0 + 1:
            # Unlink only this run's ephemeral RAM array, the open mmap remains live until exit.
            if (cache / "rgb.npy").samefile(windows.rgb.filename):
                (cache / "rgb.npy").unlink()

        if step in SAVES:
            ck = checkpoint(step, p, opt, run)
            score = validate(engine, p, valset)
            save(ck / "validation.json", dict(step=step, val_loss=score, windows=16))
            best = OUT / "checkpoints/best"
            if not best.exists() or score < read(best / "validation.json")["val_loss"]:
                tmp = best.with_name(".best.tmp")
                if tmp.is_symlink():
                    tmp.unlink()
                tmp.symlink_to(ck.name)
                tmp.replace(best)
            log(step=step, val_loss=score, validation_windows=16, checkpoint=ck.name)
    print("COMPLETED 10000")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--width", type=int, default=2, choices=[1, 2, 3])
    ap.add_argument("--resident", type=int, default=0)
    ap.add_argument("--cache", type=Path, required=True)
    ap.add_argument("--resume", action="store_true")
    with (OUT.parent / ".pi0_g3_raw10k.lock").open("a") as h:
        fcntl.flock(h, fcntl.LOCK_EX | fcntl.LOCK_NB)
        run(ap.parse_args())
