"""Raw10k action sampler for the private MuJoCo SSH protocol."""
import os,sys,time,contextlib,base64,zlib,signal,json
from pathlib import Path
import numpy as np
import jax
from flax.traverse_util import flatten_dict,unflatten_dict
import flax.nnx as nnx
from openpi.models import model,tokenizer
from pi0_g1_core import CFG,SUFFIX,LAYERS,BF
from prepare_pi0_g1 import ROOT,BASE,DATA,read,digest,resize,norm,denorm
from train_pi0_g1 import load_tree
from g1_eval_policy import encode,sample,report,send
SHA='f6c8faaf2040ea0db0e819af14448eb5f71e007d2e3f3e380a521be01c30f6e3'

def init(release=None, base=BASE):
    """Use the original experiment checks, or a verified standalone release."""
    if len(jax.devices("gpu")) != 1:
        raise RuntimeError("Select exactly one GPU using CUDA_VISIBLE_DEVICES")
    dev=jax.devices('gpu')[0]
    if release is None:
        assert os.environ['G1_INDEX']!='2'
        ck,meta=experiment_checkpoint()
    else:
        ck,meta=release
    cfg=meta['config']
    if digest(base/'_METADATA')!=cfg['base_meta'] or digest(ck/'stats.json')!=cfg['stats']:
        raise ValueError('Base checkpoint or normalization stats mismatch')
    return build_policy(ck,meta,base,dev,release is not None)

def experiment_checkpoint():
    run=ROOT/'outputs/panda_pi0_g3_raw10k'
    step=int(os.environ['RAW_EVAL_STEP'])
    ck=run/'checkpoints'/f'{step:06d}'
    meta=read(ck/'checkpoint.json')
    cfg=meta['config']
    assert cfg['name']=='pi0_g3_raw10k' and cfg['source']=='raw_dataset' and meta['step']==step and meta['verified'] and cfg==read(run/'run.json')
    assert cfg['base_meta']==digest(BASE/'_METADATA') and digest(ck/'stats.json')==cfg['stats']
    assert digest(run/'manifest.json')==cfg['dataset_sha256']==SHA
    assert cfg['parent_step']==25000 and cfg['test_episodes']==16 and cfg['episodes']==128
    data=read(run/'manifest.json')
    assert data['splits']['test']==[8,23,30,46,49,50,56,65]
    assert [(r['seed'],r['color']) for r in read(run/'episodes.json')['test']]==[(s,c) for s in data['splits']['test'] for c in ('red','blue')]
    return ck,meta

def build_policy(ck,meta,base,dev,public):
    cfg=meta['config']
    step=meta['step']
    adapter=ck/'adapters.npz'
    weight=digest(adapter)
    if weight!=meta['sha256'][adapter.name]:
        raise ValueError('Adapter checksum mismatch')
    stats=read(ck/'stats.json')
    report('RAW10K_CHECKPOINT_OK',weight,(dev.memory_stats() or {}).get('bytes_limit'))
    cpu=jax.devices('cpu')[0]
    with jax.default_device(cpu):
        restored=model.restore_params(base,restore_type=np.ndarray)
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
        if not public:
            with np.load(DATA/'prompts.npz') as z:
                assert np.array_equal(ids,z['tokens']) and np.array_equal(mask,z['mask'])
                assert np.array_equal(emb,z['embedding'].view(BF))
    report('RAW10K_PARAMS_LOADED')
    # In staged mode the image and action networks occupy GPU memory in turn.
    staged=os.environ.get('RAW_STAGED','0')=='1'
    host_v=restored['PaliGemma']['img']
    host_p=jax.tree.map(np.asarray,(llm,trained['suffix'],trained['out']))
    if staged:
        assert os.environ.get('XLA_PYTHON_CLIENT_ALLOCATOR')=='platform'
        report('STAGED_BYTES',sum(x.nbytes for x in jax.tree.leaves(host_v)),sum(x.nbytes for x in jax.tree.leaves(host_p)))
        v=params=None
    else:
        v=jax.device_put(host_v,dev)
        params=jax.device_put(host_p,dev)
        host_v=host_p=None
    def predict(rgb,state,task,seed):
        c=tasks.index(task)
        s=np.pad(norm(np.asarray(state,np.float32),stats,'state'),(0,24))[None]
        vision=jax.device_put(host_v,dev) if staged else v
        images=encode(vision,np.stack([resize(im) for im in rgb]))
        if staged:
            images.block_until_ready()
            del vision
        policy=jax.device_put(host_p,dev) if staged else params
        noise=jax.random.normal(jax.random.key(seed),(1,50,32))
        x=sample(*policy,images[None],emb[c:c+1],mask[c:c+1],s,noise)
        actions=denorm(np.asarray(x[0]),stats,'action')
        assert actions.shape==(50,8) and np.isfinite(actions).all()
        return actions,ids[c,mask[c]].tolist()
    # Warm-up on an independent neutral frame, never use expert actions in inference.
    if not public:
        predict(np.zeros((2,256,256,3),np.uint8),stats['state']['mean'],tasks[0],42)
    report('RAW10K_READY',dev.memory_stats())
    info=dict(ready=True,staged=staged,checkpoint=str(ck),step=step,stats_sha256=cfg['stats'],manifest_sha256=None if public else SHA,weight_sha256=weight,
              gpu_index=int(os.environ.get('G1_INDEX','0')),gpu_uuid=os.environ.get('CUDA_VISIBLE_DEVICES',''),
              source_sha256={f.name:digest(f) for f in [Path(__file__),ROOT/'scripts/g1_eval_policy.py']},flow_steps=10,action_horizon=50)
    return predict,info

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
