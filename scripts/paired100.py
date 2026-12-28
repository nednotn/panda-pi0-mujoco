"""Isolated raw_dataset4 conversion, readback, and launch using the original training loop."""
import argparse, fcntl, hashlib, importlib.metadata, json, shutil, tempfile, time, os
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
from types import SimpleNamespace
import numpy as np
from check_paired100 import ROOT, NAME, DATA, LOG, OUT, SHA, inventory, episode, p

SAMPLES=(0,51,118,167)
def checked():
    p.require(importlib.metadata.version('lerobot').split('+')[0]=='0.4.4','version mismatch')
    m=inventory()
    proof=json.loads((LOG/'raw_check.json').read_bytes())
    p.require(proof['passed'] and not proof['errors'] and len(proof['checks'])==100 and
              proof['sha256']==SHA,'unverified sources')
    p.require(m==json.loads((LOG/'manifest.json').read_bytes()),'manifest differs')
    return m

def image_hash(x):
    return hashlib.sha256(x.tobytes()).digest()

def convert(work,name,rows):
    from lerobot.datasets.lerobot_dataset import LeRobotDataset
    ds=LeRobotDataset.create(repo_id='local/panda_'+name,root=work/name,fps=p.FPS,features=p.features(),
            robot_type='franka_panda',use_videos=False,image_writer_threads=6)
    references=[]
    try:
        for r in rows:
            e=episode(r)
            for t in range(p.T):
                ds.add_frame({p.STATE:e['state'][t],p.ACTION:e['action'][t],'task':e['task'],
                    **{key:e[cam][t] for cam,key in p.CAMS.items()}})
            ds.save_episode()
            references.append((e['state'].copy(),e['action'].copy(),e['task'],{
                (cam,t):image_hash(e[cam][t]) for t in SAMPLES for cam in p.CAMS}))
            del e
            if len(references)%10==0 or len(references)==1:
                print(time.ctime(),'CONVERT',name,len(references),'/',len(rows),flush=True)
    finally:
        ds.stop_image_writer()
        ds.finalize()
    return references

def verify(stage,name,refs):
    import torch
    ds=p.open_split(stage,name)
    p.require(ds.num_episodes==len(refs) and len(ds)==len(refs)*p.T and ds.fps==p.FPS,'size')
    for k in [p.STATE,p.ACTION,*p.CAMS.values()]:
        for stat in ['mean','std']:
            p.require(np.isfinite(ds.meta.stats[k][stat]).all(),f'invalid {k}.{stat}')
    for i,k in enumerate([p.STATE,p.ACTION]):
        v=np.concatenate([r[i] for r in refs]).astype('float64')
        for stat,truth in [('mean',v.mean(axis=0)),('std',v.std(axis=0))]:
            np.testing.assert_allclose(ds.meta.stats[k][stat],truth,rtol=1e-4,atol=1e-5)
    for i,(states,actions,task,hashes) in enumerate(refs):
        for t in SAMPLES:
            row=ds[i*p.T+t]
            p.require(row['task']==task and int(row['episode_index'])==i and int(row['frame_index'])==t,'task or order')
            n=min(p.CHUNK,p.T-t)
            np.testing.assert_array_equal(row[p.STATE].numpy(),states[t])
            np.testing.assert_array_equal(row[p.ACTION][:n].numpy(),actions[t:t+n])
            p.require(row['action_is_pad'].tolist()==[False]*n+[True]*(p.CHUNK-n),'padding')
            for cam,k in p.CAMS.items():
                recovered=(row[k].permute(1,2,0).numpy()*255).round().astype(np.uint8)
                p.require(image_hash(recovered)==hashes[cam,t],f'pixel mismatch {name} {i} {t} {k}')
    print(time.ctime(),'READBACK PASS',name,ds.num_episodes,len(ds),flush=True)
    return dict(episodes=ds.num_episodes,frames=len(ds),samples=len(refs)*len(SAMPLES))

def build_split(dest,name,rows):
    with tempfile.TemporaryDirectory(dir='/tmp',prefix=NAME+'_') as fast:
        refs=convert(Path(fast),name,rows)
        shutil.copytree(Path(fast)/name,dest/name)
        return verify(dest,name,refs)

def recheck(dest,name,rows):
    from concurrent.futures import ThreadPoolExecutor
    def reference(r):
        e=episode(r)
        return (e['state'].copy(),e['action'].copy(),e['task'],{
            (cam,t):image_hash(e[cam][t]) for t in SAMPLES for cam in p.CAMS})
    refs=[]
    with ThreadPoolExecutor(3 if name=='train' else 1) as pool:
        for ref in pool.map(reference,rows):
            refs.append(ref)
            if len(refs)%20==0: print(time.ctime(),'RECHECK',name,len(refs),flush=True)
    return verify(dest,name,refs)

def prepare(m,stage=None):
    p.require(not DATA.exists(),'data output already exists')
    if stage:
        dest=DATA.parent/stage
        p.require(dest.is_dir() and dest.parent==DATA.parent and dest.name.startswith(NAME+'_stage_') and not dest.is_symlink(),'invalid stage')
    else:
        dest=Path(tempfile.mkdtemp(dir=DATA.parent,prefix=NAME+'_stage_'))
    print('STAGE',dest,flush=True)
    with ProcessPoolExecutor(3) as pool:
        jobs={k:pool.submit(recheck if stage else build_split,dest,k,v) for k,v in m['episodes'].items()}
        status={k:j.result() for k,j in jobs.items()}
    p.dump(dest/'manifest.json',m)
    p.dump(dest/'checks.json',dict(passed=True,splits=status,manifest_sha256=p.digest(dest/'manifest.json')))
    p.require(not DATA.exists(),'target conflict')
    dest.rename(DATA)
    print('PREPARED',DATA,status,flush=True)

def train(m,opt):
    import torch
    p.require(SHA==(LOG/'vm_manifest_sha256.txt').read_text().strip(),'source VM mismatch')
    p.require(json.loads((DATA/'manifest.json').read_bytes())==m,'wrong manifest')
    check=json.loads((DATA/'checks.json').read_bytes())
    p.require(check['passed'] and check['manifest_sha256']==p.digest(DATA/'manifest.json'),'unverified conversion')
    p.require(torch.cuda.is_available() and torch.cuda.device_count()==1,'one CUDA card required')
    print('GPU',os.environ['CUDA_VISIBLE_DEVICES'],torch.cuda.get_device_name(0),flush=True)
    args=SimpleNamespace(command=opt.command,device='cuda',out=OUT,data=DATA,seed=42,workers=0,
          batch_size=4,steps=40000,lr=1e-4,save_every=5000,
          base=str(ROOT/'models/smolvla_base'),vlm=str(ROOT/'models/SmolVLM2-500M-Video-Instruct'))
    print('Training arguments',args,flush=True)
    p.fit(args)

if __name__=='__main__':
    parser=argparse.ArgumentParser()
    parser.add_argument('--stage')
    parser.add_argument('command',choices=['prepare','run','resume'])
    opt=parser.parse_args()
    with (OUT.parent/('.'+NAME+'.lock')).open('a') as lock:
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        m=checked()
        if opt.command=='prepare':
            prepare(m,opt.stage)
        else:
            train(m,opt)
