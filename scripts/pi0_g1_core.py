"""Low-memory OpenPI pi0 execution. Stream unchanged BF16 blocks, keep LoRA differentiable."""
import os, gc, math, json, time
from pathlib import Path
from prepare_pi0_g1 import BASE, ROOT, DATA, SETUP, SHA, digest, read, save, batch_window
import numpy as np
import jax
import jax.numpy as jnp
import flax.nnx as nnx
from flax.traverse_util import flatten_dict, unflatten_dict
from openpi.models import pi0,pi0_config,model,gemma
import ml_dtypes
BF=ml_dtypes.bfloat16
CFG=pi0_config.Pi0Config(paligemma_variant="gemma_2b_lora",action_expert_variant="gemma_300m_lora",action_horizon=50)
CONFIGS=(gemma.get_config(CFG.paligemma_variant),gemma.get_config(CFG.action_expert_variant))
BLOCK=gemma.Block(configs=CONFIGS)
LAYERS=('PaliGemma','llm','layers')
SUFFIX=('action_in_proj','action_time_mlp_in','action_time_mlp_out','state_proj')
def host(x):return np.asarray(x)
def load_base():
    with jax.default_device(jax.devices('cpu')[0]):
        restored=model.restore_params(BASE,restore_type=np.ndarray)
        abstract=nnx.eval_shape(CFG.create,jax.random.key(0))
        flat=flatten_dict(nnx.state(abstract).to_pure_dict())
    w=flatten_dict(restored)
    assert all(k in flat and v.shape==flat[k].shape for k,v in w.items())
    missing=sorted(set(flat)-set(w))
    assert len(missing)==20 and all('lora' in k[-1] and k[:3]==LAYERS for k in missing)
    rng=np.random.default_rng(42)
    # Both factors use the normal(0.01) initialization of the OpenPI LoRA config.
    adapters={k[3:]:rng.standard_normal(flat[k].shape,dtype=np.float32)*np.float32(.01) for k in missing}
    assert sum(a.size for a in adapters.values())==49987584
    layers={k[3:]:np.asarray(x,BF) for k,x in w.items() if k[:3]==LAYERS}
    fixed=w['PaliGemma','llm','final_norm_1','scale'].astype(BF)
    train={k:restored[k] for k in (*SUFFIX,'action_out_proj')}
    train=jax.tree.map(lambda x:np.array(x,dtype=np.float32),train)
    del restored,w,abstract
    gc.collect()
    return layers,fixed,train,adapters

def linear(p,x):return x@p['kernel']+p['bias']

def start(proj,batch):
    # Equivalent to Pi0.embed_suffix for non-pi05, with real 8-D states right padded to 32.
    img,text,mask,state,xt,t,valid=batch
    v=linear(proj['state_proj'],state)[:,None]
    a=linear(proj['action_in_proj'],xt)
    tf=pi0.posemb_sincos(t,1024,min_period=4e-3,max_period=4.)
    a=jnp.concatenate([a,jnp.broadcast_to(tf[:,None],a.shape)],axis=-1)
    a=linear(proj['action_time_mlp_out'],jax.nn.swish(linear(proj['action_time_mlp_in'],a)))
    suffix=jnp.concatenate((v,a),axis=1).astype(jnp.bfloat16)
    # Omit the fully masked third camera. It contributes neither positions nor key/value tokens.
    prefix=jnp.concatenate([img.reshape(len(img),512,2048),text],axis=1)
    inputs=jnp.concatenate([jnp.ones((len(img),512),bool),mask,jnp.ones((len(img),1),bool),valid],axis=1)
    ar=jnp.zeros(inputs.shape[1],bool).at[prefix.shape[1]:prefix.shape[1]+2].set(True)
    return (prefix,suffix),(jnp.cumsum(inputs,axis=1)-1,pi0.make_attn_mask(inputs,ar)[:,None])

def forward_group(ad,x,base,pa):
    pos,mask=pa
    def layer(xs,p):
        out,_=BLOCK.apply({'params':unflatten_dict(p)},xs,None,pos,mask,(None,None),True)
        return tuple(out),None
    return jax.lax.scan(jax.checkpoint(layer,prevent_cse=False),x,{**base,**ad})[0]

def end(proj,x,scale):
    h=gemma.RMSNorm().apply({'params':{'scale':scale}},x[1],None)[0]
    return linear(proj,h[:,-50:].astype(jnp.float32))
def loss8(y,v,valid):
    sq=jnp.square(y[...,:8]-v[...,:8])
    return (sq*valid[...,None]).sum()/jnp.maximum(valid.sum()*8,1)

def last(proj,x,scale,v,valid):
    return loss8(end(proj,x,scale),v,valid)

def backward_group(ad,x,base,pa,dy):
    _,pull=jax.vjp(lambda a,z:forward_group(a,z,base,pa),ad,x)
    return pull(dy)
def backward_start(proj,batch,dy):
    _,pull=jax.vjp(lambda p:start(p,batch)[0],proj)
    return pull(dy)[0]

jstart=jax.jit(start)
jfwd=jax.jit(forward_group)
jback=jax.jit(backward_group)
jinput=jax.jit(backward_start)
jlast=jax.jit(jax.value_and_grad(last,argnums=(0,1)))
jend=jax.jit(end)
jadd=jax.jit(lambda a,b:jax.tree.map(jnp.add,a,b),donate_argnums=(0,))
jdiv=jax.jit(lambda a:jax.tree.map(lambda x:x*.25,a),donate_argnums=(0,))

def prepare_params(width):
    assert 18%width==0
    layers,fixed,train,ad=load_base()
    def chunks(obj):
        return tuple({k:np.ascontiguousarray(a[i:i+width]) for k,a in obj.items()} for i in range(0,18,width))
    return chunks(layers),fixed,dict(suffix={k:train[k] for k in SUFFIX},out=train['action_out_proj'],lora=chunks(ad))

class Engine:
    def __init__(self,width,dev,resident=0):
        self.dev=dev
        self.host,self.scale,self.initial=prepare_params(width)
        self.scale=jax.device_put(self.scale,dev)
        self.resident=[jax.device_put(b,dev) for b in self.host[:resident]]
        print('PARAMS',sum(x.size for x in jax.tree.leaves(self.initial)), 'group_width',width,'resident_groups',len(self.resident),flush=True)
    def group(self,i):
        if i<len(self.resident):return self.resident[i]
        return jax.device_put(self.host[i],self.dev)

    def run(self,p,examples,train=True):
        # Each group stays on the GPU for all four separate microbatches.
        inputs=[jax.device_put(ex[0],self.dev) for ex in examples]
        xs,pa=zip(*(jstart(p['suffix'],x) for x in inputs))
        stack=[]
        for i,ad in enumerate(p['lora']):
            b=self.group(i)
            if train: stack.append(xs)
            xs=tuple(jfwd(ad,x,b,t) for x,t in zip(xs,pa))
            jax.block_until_ready(xs)
            del b
        if not train:return [jend(p['out'],x,self.scale) for x in xs]
        losses=[];dys=[];out=None
        for x,(inp,v) in zip(xs,examples):
            loss,(g,dy)=jlast(p['out'],x,self.scale,jax.device_put(v,self.dev),jax.device_put(inp[-1],self.dev))
            losses.append(loss);dys.append(dy)
            out=g if out is None else jadd(out,g)
        parts=[]
        for i in reversed(range(len(p['lora']))):
            b=self.group(i)
            total=None;dx=[]
            for x,t,dy in zip(stack.pop(),pa,dys):
                g,grad=jback(p['lora'][i],x,b,t,dy)
                total=g if total is None else jadd(total,g)
                dx.append(grad)
            jax.block_until_ready((total,dx))
            parts.append(total);dys=dx
            del b
        suffix=None
        for x,dy in zip(inputs,dys):
            g=jinput(p['suffix'],x,dy)
            suffix=g if suffix is None else jadd(suffix,g)
        assert len(inputs)==4
        grads=jdiv(dict(suffix=suffix,out=out,lora=tuple(reversed(parts))))
        return float(np.mean(jax.device_get(losses))),grads

class Windows:
    def __init__(self):
        r=read(DATA/'ready.json')
        assert r['manifest']==SHA and digest(DATA/'stats.json')==r['stats_sha'] and digest(DATA/'panda.npz')==r['panda_sha']
        features=read(DATA/'features.json')
        assert features['manifest']==SHA and len(features['episodes'])==32 and features['prompts']==digest(DATA/'prompts.npz')
        self.vis=[]
        for ep,record in enumerate(features['episodes']):
            src=DATA/f'vision_{ep:02d}.npy'
            if not src.exists():src=Path(record['staging'])
            assert record['episode']==ep and digest(src)==record['sha256']
            self.vis.append(np.load(src,mmap_mode='r'))
        with np.load(DATA/'prompts.npz') as z:
            self.text=z['embedding'].view(BF);self.mask=z['mask']
            assert self.mask.dtype==bool and not np.array_equal(z['tokens'][0],z['tokens'][1])
        with np.load(DATA/'panda.npz') as z:self.s=z['state'];self.a=z['action']
        self.entries=read(DATA/'manifest.json')['episodes']
    def get(self,index,rng):
        ep,i=divmod(int(index),168)
        state,y,valid=batch_window(self.s,self.a,ep,i)
        c=('red','blue').index(self.entries[ep]['color'])
        img=self.vis[ep][i].view(BF)
        noise=rng.standard_normal(y.shape,dtype=np.float32)
        t=np.float32(rng.beta(1.5,1)*.999+.001)
        xt=t*noise+(1-t)*y
        return (img[None],self.text[c:c+1],self.mask[c:c+1],state[None],xt[None],np.array([t]),valid[None]),(noise-y)[None]
    def sample(self,step):
        rng=np.random.default_rng([42,step])
        return [self.get(i,rng) for i in rng.integers(0,5376,size=4)]
