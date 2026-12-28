"""G1 action sampler for the private MuJoCo SSH protocol."""
import os,sys,time,contextlib,base64,zlib,signal,json
from pathlib import Path
import numpy as np
import jax
import jax.numpy as jnp
from flax.traverse_util import flatten_dict,unflatten_dict
import flax.nnx as nnx
from openpi.models import gemma,model,pi0,siglip,tokenizer
from pi0_g1_core import CONFIGS,CFG,SUFFIX,LAYERS,BF,start,linear
from prepare_pi0_g1 import ROOT,BASE,DATA,SHA,read,digest,resize,norm,denorm
from train_pi0_g1 import load_tree
LLM=gemma.Module(configs=CONFIGS,embed_dtype="bfloat16")
VISION=siglip.Module(num_classes=2048,variant="So400m/14",pool_type="none",scan=True,dtype_mm="bfloat16")

@jax.jit
def encode(v,rgb):
    return VISION.apply({"params":v},rgb.astype(jnp.float32)/127.5-1.,train=False)[0].astype(jnp.bfloat16)

@jax.jit
def sample(llm,suf,out,img,text,mask,state,noise):
    # Use official prefix KV caching. The absent third camera has no valid tokens.
    prefix=jnp.concatenate((img.reshape(1,512,2048),text),axis=1)
    pm=jnp.concatenate((jnp.ones((1,512),bool),mask),axis=1)
    _,kv=LLM.apply({"params":llm},[prefix,None],positions=jnp.cumsum(pm,axis=1)-1,
                   mask=pi0.make_attn_mask(pm,jnp.zeros(pm.shape[1],bool)))
    def step(i,carry):
        x,t=carry
        (_,tokens),(pos,att)=start(suf,(img,text,mask,state,x,t,jnp.ones((1,50),bool)))
        (_,h),_=LLM.apply({"params":llm},[None,tokens],positions=pos[:,-51:],mask=att[:,0,-51:],kv_cache=kv)
        vel=linear(out,h[:,-50:].astype(jnp.float32))
        return x-.1*vel,t-.1
    return jax.lax.fori_loop(0,10,step,(noise,jnp.ones((1,),jnp.float32)))[0]

def report(*args):
    print(*args,file=sys.stderr,flush=True)

def init():
    assert os.environ['G1_INDEX']!='2' and len(jax.devices("gpu"))==1
    dev=jax.devices('gpu')[0]
    run=ROOT/'outputs/panda_pi0_g1'
    ck=run/'checkpoints/005000'
    meta=read(ck/'checkpoint.json')
    cfg=meta['config']
    assert meta['step']==5000 and meta['verified'] and cfg==read(run/'run.json')
    assert cfg['base_meta']==digest(BASE/'_METADATA') and digest(ck/'stats.json')==cfg['stats']
    assert digest(run/'manifest.json')==cfg['dataset_sha256']==SHA
    adapter=ck/'adapters.npz'
    weight=digest(adapter)
    assert weight==meta['sha256'][adapter.name]
    stats=read(ck/'stats.json')
    report('G1_CHECKPOINT_OK',weight,dev.memory_stats()['bytes_limit'])
    cpu=jax.devices('cpu')[0]
    with jax.default_device(cpu):
        restored=model.restore_params(BASE,restore_type=np.ndarray)
        abstract=nnx.eval_shape(CFG.create,jax.random.key(0))
        flat=flatten_dict(nnx.state(abstract).to_pure_dict())
        missing=sorted(set(flat)-set(flatten_dict(restored)))
        assert len(missing)==20 and all('lora' in k[-1] and k[:3]==LAYERS for k in missing)
        width=cfg['group_width']
        chunk={k[3:]:jax.ShapeDtypeStruct((width,*flat[k].shape[1:]),np.float32) for k in missing}
        template=dict(lora=(chunk,)*(18//width),suffix={k:restored[k] for k in SUFFIX},out=restored['action_out_proj'])
        template=jax.tree.map(lambda a:jax.ShapeDtypeStruct(a.shape,np.float32),template)
        trained=load_tree(adapter,template,cpu)
        llm=restored['PaliGemma']['llm']
        vocab=llm.pop('embedder')['input_embedding']
        llm=jax.tree.map(lambda x:np.asarray(x,BF),llm)
        ad=jax.tree.map(lambda *arr:np.concatenate(arr),*trained['lora'])
        llm['layers']=unflatten_dict({**flatten_dict(llm['layers']),**ad})
        tasks=[f'Pick up the {c} cube and place it on the plate.' for c in ('red','blue')]
        tok=tokenizer.PaligemmaTokenizer(48)
        ids,mask=map(np.stack,zip(*(tok.tokenize(x) for x in tasks)))
        emb=(vocab[ids].astype(BF)*BF(np.sqrt(2048))).astype(BF)
        with np.load(DATA/'prompts.npz') as z:
            assert np.array_equal(ids,z['tokens']) and np.array_equal(mask,z['mask'])
            assert np.array_equal(emb,z['embedding'].view(BF))
    report('G1_PARAMS_LOADED')
    v=jax.device_put(restored['PaliGemma']['img'],dev)
    params=jax.device_put((llm,trained['suffix'],trained['out']),dev)
    def predict(rgb,state,task,seed):
        c=tasks.index(task)
        s=np.pad(norm(np.asarray(state,np.float32),stats,'state'),(0,24))[None]
        images=encode(v,np.stack([resize(im) for im in rgb]))
        noise=jax.random.normal(jax.random.key(seed),(1,50,32))
        x=sample(*params,images[None],emb[c:c+1],mask[c:c+1],s,noise)
        actions=denorm(np.asarray(x[0]),stats,'action')
        assert actions.shape==(50,8) and np.isfinite(actions).all()
        return actions,ids[c,mask[c]].tolist()
    # Warm-up on an independent neutral frame, never use expert actions in inference.
    predict(np.zeros((2,256,256,3),np.uint8),stats['state']['mean'],tasks[0],42)
    report('G1_READY',dev.memory_stats())
    info=dict(ready=True,checkpoint=str(ck),manifest_sha256=SHA,weight_sha256=weight,
              gpu_index=int(os.environ['G1_INDEX']),gpu_uuid=os.environ['CUDA_VISIBLE_DEVICES'],
              source_sha256={f.name:digest(f) for f in [Path(__file__)]},flow_steps=10,action_horizon=50)
    return predict,info

def send(data):
    print(json.dumps(data,allow_nan=False,separators=(',',':')),flush=True)

if __name__=='__main__':
    with contextlib.redirect_stdout(sys.stderr):
        predict,info=init()
    send(info)
    signal.alarm(240)
    for line in sys.stdin:
        signal.alarm(240)
        r=json.loads(line)
        rgb=np.frombuffer(zlib.decompress(base64.b64decode(r['obs']['rgb'],validate=True)),np.uint8).reshape(2,256,256,3)
        began=time.monotonic()
        with contextlib.redirect_stdout(sys.stderr):
            actions,tokens=predict(rgb,r['obs']['state'],r['task'],r['noise_seed'])
        send(dict(id=r['id'],step=r['step'],actions=actions.tolist(),tokens=tokens,seconds=time.monotonic()-began))
