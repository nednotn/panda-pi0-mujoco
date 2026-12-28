"""G1 training. Compact checkpoints require the verified immutable pi0_base."""
from pi0_g1_core import *
import argparse,fcntl,sys,shutil,hashlib,tempfile
import optax

OUT=ROOT/'outputs/panda_pi0_g1'
SAVES=(1,500,1000,2000,3000,5000)
lr=optax.warmup_cosine_decay_schedule(init_value=5.e-5/250,peak_value=5.e-5,warmup_steps=250,decay_steps=5000,end_value=5.e-6)
tx=optax.chain(optax.clip_by_global_norm(1.),optax.adamw(lr,weight_decay=1e-4))
def module_norms(gr):
    vl={};ae={}
    for k,v in gr['lora'][0].items():
        group=ae if k[0]=='mlp_1' or any(piece.endswith('_1') for piece in k) else vl
        group[k]=[g[k] for g in gr['lora']]
    return {k:optax.global_norm(g) for k,g in dict(language=vl,expert=ae,state=gr['suffix']['state_proj'],action_input=gr['suffix']['action_in_proj'],time_in=gr['suffix']['action_time_mlp_in'],time_out=gr['suffix']['action_time_mlp_out'],action_output=gr['out']).items()}

def apply(p,o,g):
    updates,new_o=tx.update(g,o,p)
    return optax.apply_updates(p,updates),new_o,optax.global_norm(g)
update=jax.jit(apply,donate_argnums=(0,1,2))
measure=jax.jit(module_norms)
initialize=jax.jit(tx.init)

def store_tree(file,x):
    vals,tree=jax.tree.flatten(x)
    arr=[np.asarray(v) for v in vals]
    assert all(np.all(np.isfinite(a)) for a in arr)
    np.savez(file,*arr)
    with np.load(file,allow_pickle=False) as z:
        assert len(z.files)==len(arr)
        for i,a in enumerate(arr):
            assert np.array_equal(a,z[f'arr_{i}']),file
    return digest(file)
def load_tree(file,template,dev):
    vals,tree=jax.tree.flatten(template)
    with np.load(file,allow_pickle=False) as z:
        assert len(z.files)==len(vals)
        data=[]
        for i,a in enumerate(vals):
            v=z[f'arr_{i}']
            assert v.shape==a.shape and v.dtype==a.dtype and np.isfinite(v).all()
            data.append(jax.device_put(v,dev))
    return tree.unflatten(data)
def checkpoint(step,p,opt,config):
    root=OUT/'checkpoints'
    root.mkdir(exist_ok=True)
    target=root/f'{step:06d}'
    assert not target.exists()
    with tempfile.TemporaryDirectory(dir=root,prefix='.partial-') as tmp:
        f=Path(tmp)
        hashes={k:store_tree(f/k,v) for k,v in [('adapters.npz',p),('adam.npz',opt)]}
        shutil.copy2(DATA/'stats.json',f/'stats.json')
        save(f/'checkpoint.json',dict(step=step,config=config,sha256=hashes,verified=True))
        f.rename(target)
    link=root/'.last.tmp'
    if link.is_symlink():link.unlink()
    link.symlink_to(target.name)
    link.replace(root/'last')
    print('CHECKPOINT_VERIFIED',step,target,flush=True)
    return target

def log(**data):
    row=json.dumps(data,allow_nan=False)
    with (OUT/'metrics.jsonl').open('a') as f:f.write(row+'\n')
    print(row,flush=True)
def run(args):
    from encode_pi0_g1 import gpu
    dev=gpu()
    assert read(SETUP/'reference.json')['status']=='PASS'
    windows=Windows()
    run=dict(name='pi0_g1',seed=42,base=str(BASE),dataset_sha256=SHA,frames=5376,episodes=32,
        model='pi0_base',language='gemma_2b_lora',expert='gemma_300m_lora',frozen='vision+embedding+base transformer',
        action='absolute',state='full',dimension=8,model_dim=32,mask_tail=True,mask_dimensions=True,chunk=50,augmentation=False,
        batch_size=4,micro_batch=1,grad_accum=4,steps=5000,lr=5e-5,final_lr=5e-6,warmup=250,clip=1.,weight_decay=1.e-4,
        schedule='cosine',checkpoints=list(SAVES),group_width=args.width,stats=digest(DATA/'stats.json'),
        cache=digest(DATA/'features.json'),base_meta=digest(BASE/'_METADATA'))
    if args.resume:
        assert read(OUT/'run.json')==run
    else:
        assert not OUT.exists(), 'Output already exists; use --resume if a checkpoint was committed'
    print('START',run,flush=True)
    engine=Engine(args.width,dev,args.resident)
    p=jax.device_put(engine.initial,dev)
    opt=initialize(p)
    step0=0
    if args.resume:
        ck=(OUT/'checkpoints/last').resolve(strict=True)
        meta=read(ck/'checkpoint.json')
        assert meta['config']==run and meta['verified']
        for fname,h in meta['sha256'].items():assert digest(ck/fname)==h
        p=load_tree(ck/'adapters.npz',p,dev)
        opt=load_tree(ck/'adam.npz',opt,dev)
        step0=meta['step']
    print('OPT_READY',dev.memory_stats(),flush=True)
    began=time.monotonic()
    total=0.;count=0
    for step in range(step0+1,5001):
        examples=windows.sample(step)
        loss,gr=engine.run(p,examples)
        if not math.isfinite(loss):raise ValueError('Loss is not finite')
        if step==step0+1:
            by_module={k:float(v) for k,v in measure(gr).items()}
            assert all(np.isfinite(v) and v>0 for v in by_module.values()),by_module
            print('BACKWARD_OK',step,loss,by_module,flush=True)
        p,opt,gn=update(p,opt,gr)
        del gr
        grad=float(gn)
        assert math.isfinite(grad) and grad>0,grad
        if step==1:
            # More than a dry run: retain this first update only after every group changed.
            changes={}
            for path,v in jax.tree_util.tree_leaves_with_path(p):
                old=engine.initial
                for part in path:old=old[part.key if hasattr(part,'key') else part.idx]
                a=np.asarray(v)
                if not np.isfinite(a).all():raise ValueError('bad updated parameter')
                changes[str(path)]=bool(np.any(a!=old))
            assert all(changes.values()),[k for k,v in changes.items() if not v]
            OUT.mkdir(exist_ok=False)
            save(OUT/'run.json',run)
            shutil.copyfile(DATA/'manifest.json',OUT/'manifest.json')
            save(OUT/'first_update.json',dict(module_grads=by_module,updated_arrays=len(changes),
                gpu=os.environ['G1_INDEX'],uuid=os.environ['CUDA_VISIBLE_DEVICES'],gpu_stats=dev.memory_stats(),
                trainable=sum(a.size for a in jax.tree.leaves(p)),resident_groups=args.resident))
        total+=loss;count+=1
        if step in (step0+1,2,5,10) or step%20==0:
            info=dev.memory_stats()
            log(step=step,train_loss=total/count,mean_over=count,grad_norm=grad,lr=float(lr(step-1)),
                elapsed_s=round(time.monotonic()-began,1),peak_mib=round(info['peak_bytes_in_use']/2**20,1),
                pool_mib=round(info.get('peak_pool_bytes',0)/2**20,1),time=time.strftime('%F %T'))
            count=0;total=0.
        if step in SAVES:
            ck=checkpoint(step,p,opt,run)
            if step==1:
                # Real reload from disk into fresh arrays. Drop the previous GPU trees first.
                del p,opt
                gc.collect()
                p=load_tree(ck/'adapters.npz',engine.initial,dev)
                opt=load_tree(ck/'adam.npz',jax.eval_shape(tx.init,p),dev)
                print('GPU_RELOAD PASS',step,flush=True)
    print('COMPLETED 5000')

if __name__=='__main__':
    ap=argparse.ArgumentParser()
    ap.add_argument('--width',type=int,default=3,choices=[1,2,3,6,9,18])
    ap.add_argument('--resident',type=int,default=0)
    ap.add_argument('--resume',action='store_true')
    with (OUT.parent/'.pi0_g1.lock').open('a') as h:
        fcntl.flock(h,fcntl.LOCK_EX|fcntl.LOCK_NB)
        run(ap.parse_args())
