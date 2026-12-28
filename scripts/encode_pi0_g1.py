"""Create a deterministic, per-episode frozen prefix cache for OpenPI pi0."""
import os,time,json,tempfile
from prepare_pi0_g1 import *
import jax,jax.numpy as jnp,ml_dtypes
from openpi.models import model,siglip,tokenizer
from flax.traverse_util import flatten_dict

BF=ml_dtypes.bfloat16
def bfpack(a):return np.asarray(a,dtype=BF).view(np.uint16)
def gpu():
    assert os.environ['G1_INDEX']!='2' and os.environ['CUDA_VISIBLE_DEVICES'].startswith('GPU-')
    assert len(jax.devices('gpu'))==1
    dev=jax.devices('gpu')[0]
    print('GPU',dev,dev.memory_stats(),flush=True)
    return dev

def main():
    dev=gpu()
    print('Loading verified pi0_base on host',flush=True)
    with jax.default_device(jax.devices('cpu')[0]):
        weights=model.restore_params(BASE,restore_type=np.ndarray)
    assert sum(a.size for a in jax.tree.leaves(weights))==3238048528
    assert all(np.isfinite(a).all() for a in jax.tree.leaves(weights))
    tok=tokenizer.PaligemmaTokenizer(48)
    vocab=weights['PaliGemma']['llm']['embedder']['input_embedding']
    tasks=[f'Pick up the {c} cube and place it on the plate.' for c in ('red','blue')]
    ids,pmask=map(np.stack,zip(*(tok.tokenize(t) for t in tasks)))
    assert not np.array_equal(ids[0],ids[1])
    emb=bfpack(vocab[ids].astype(BF)*BF(np.sqrt(2048)))
    np.savez(DATA/'prompts.npz',tokens=ids,mask=pmask,embedding=emb)
    print('PROMPTS',tasks,ids.shape,pmask.sum(axis=1),vocab.dtype)
    vision=siglip.Module(num_classes=2048,variant='So400m/14',pool_type='none',scan=True,dtype_mm='bfloat16')
    # Retain the original precision of the image encoder.
    v=jax.device_put(weights['PaliGemma']['img'],dev)
    @jax.jit
    def encode(v,rgb):
        arr=rgb.astype(jnp.float32)/127.5-1.
        return vision.apply({'params':v},arr,train=False)[0].astype(jnp.bfloat16)
    for _ in range(720):
        if (DATA/'ready.json').is_file():break
        time.sleep(5)
    assert read(DATA/'ready.json')['manifest']==SHA
    print('Begin vision',dev.memory_stats(),flush=True)
    batch=8
    records=[]
    stage=Path(tempfile.mkdtemp(prefix='panda_g1_',dir='/dev/shm'))
    print('FAST_STAGE',stage)
    for i in range(32):
        src=DATA/f'rgb_{i:02d}.npy'
        dst=DATA/f'vision_{i:02d}.npy'
        marker=dst.with_suffix('.json')
        if marker.exists() and dst.exists() and read(marker)['sha256']==digest(dst):
            records.append(read(marker))
            print('REUSE',i)
            continue
        x=np.load(src).reshape(336,224,224,3)
        dst=stage/dst.name
        tmp=dst.with_suffix('.partial')
        feat=np.lib.format.open_memmap(tmp,mode='w+',dtype=np.uint16,shape=(168,2,256,2048))
        for j in range(0,336,batch):
            y=np.asarray(encode(v,jax.device_put(x[j:j+batch],dev)))
            assert y.shape==(batch,256,2048) and np.isfinite(y).all()
            feat[j//2:(j+batch)//2]=y.view(np.uint16).reshape(-1,2,256,2048)
            if i==0 and j==0:
                assert not np.array_equal(y[0],y[1])
                print('DUAL_CAMERA_OK',y.shape,dev.memory_stats())
        feat.flush();del feat
        tmp.replace(dst)
        records.append(dict(episode=i,sha256=digest(dst),staging=str(dst)))
        save(marker,records[-1])
        print('VISION',i+1,32,time.strftime('%T'),dev.memory_stats().get('peak_bytes_in_use'))
    save(DATA/'features.json',dict(episodes=records,manifest=SHA,encoder='pi0_base',dtype='bf16',
        prompts=digest(DATA/'prompts.npz'),source=digest(Path(__file__))))
    print('VISION_READY')
if __name__=='__main__':main()
