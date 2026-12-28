"""CPU test against upstream non-streamed OpenPI, plus tail and dimension mask checks."""
from pi0_g1_core import *
from types import SimpleNamespace
from flax import linen as nn

def verify():
    assert jax.default_backend()=='cpu'
    weights,fixed,train=prepare_params(3)
    print('CPU_PARAMS',sum(v.size for v in jax.tree.leaves(train)))
    states=np.load(DATA/'panda.npz')
    state,y,valid=batch_window(states['state'],states['action'],0,167)
    grad=jax.grad(loss8)(jnp.ones((1,50,32)),jnp.zeros((1,50,32)),jnp.array(valid[None]))
    assert np.count_nonzero(grad)==8 and not np.any(grad[:,1:]) and not np.any(grad[:,:,8:])
    print('MASK_GRAD_OK',np.count_nonzero(grad))
    with np.load(DATA/'prompts.npz') as z:
        text=jnp.array(z['embedding'][:1].view(BF));mask=jnp.array(z['mask'][:1])
    rng=np.random.default_rng(980)
    noisy=jnp.asarray(rng.standard_normal((1,50,32),dtype=np.float32))
    state=jnp.array(state[None]); t=jnp.array([.57])
    batch=(jnp.zeros((1,2,256,2048),jnp.bfloat16),text,mask,state,noisy,t,jnp.ones((1,50),bool))
    x,(pos,att)=jstart(train['suffix'],batch)
    original=nnx.eval_shape(CFG.create,jax.random.key(0))
    for k in SUFFIX+('action_out_proj',):
        proj=getattr(original,k)
        params=train['out'] if k=='action_out_proj' else train['suffix'][k]
        proj.kernel.value=jnp.asarray(params['kernel'])
        proj.bias.value=jnp.asarray(params['bias'])
    obs=model.Observation(images={},image_masks={},state=state)
    suf,sm,sa,_=original.embed_suffix(obs,noisy,t)
    np.testing.assert_allclose(np.asarray(suf.astype(jnp.bfloat16),float),np.asarray(x[1],float),atol=.018,rtol=.025)
    print('SUFFIX_OK')
    # Compare a full 18-block pass with a short prefix, using the identical weights.
    n=14
    x0=(text[:,:n],suf.astype(jnp.bfloat16))
    am=pi0.make_attn_mask(jnp.concatenate([mask[:,:n],sm],axis=1),jnp.concatenate([jnp.zeros(n,bool),sa]))
    positions=jnp.arange(n+51)[None].astype(jnp.int32)
    x=x0
    for w,a in zip(weights,train['lora']):
        x=jfwd(a,x,w,(positions,am[:,None]))
    pred=jend(train['out'],x,fixed)
    layers=jax.tree.map(lambda *arr:np.concatenate(arr),*[{**w,**a} for w,a in zip(weights,train['lora'])])
    params={'layers':unflatten_dict(layers),'final_norm_1':{'scale':fixed},'final_norm':{'scale':np.zeros(2048,BF)}}
    llm=gemma.Module(configs=CONFIGS,embed_dtype='bfloat16')
    out=llm.apply({'params':params},list(x0),positions=positions,mask=am,adarms_cond=[None,None])[0][1]
    expected=original.action_out_proj(out[:,-50:])
    delta=np.asarray(pred-expected)
    print('REFERENCE',delta.shape,'max_abs',float(np.abs(delta).max()),'mean_abs',float(np.abs(delta).mean()))
    np.testing.assert_allclose(np.asarray(pred),np.asarray(expected),atol=.035,rtol=.04)
    # Trace the gradient with active padding, without actually training on CPU.
    yshape=jax.eval_shape(backward_group,train['lora'][0],x0,weights[0],(positions,am[:,None]),x0)
    assert len(yshape[0])==20
    save(SETUP/'reference.json',dict(status='PASS',max_abs_delta=float(np.abs(delta).max()),mask_grads=8,layers=18))
    print('CPU_REFERENCE_PASS')
if __name__=='__main__':verify()
