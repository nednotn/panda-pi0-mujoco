"""Run 320 raw_dataset5 tasks for the raw10k checkpoint and save matched closed-loop data, using identical reset inputs per layout."""
from pathlib import Path
import json, sys, time, base64, zlib, hashlib, subprocess
from contextlib import ExitStack
import numpy as np
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from run_closed_loop import ROOT,VM,SERVER,PYTHON,worker,write_json,summary,episode,COLORS
from audit_closed_loop import audit
from diagnose_grasps import analyze

import os
step=6000
out=ROOT/f'reports/closed_loop/pi0_raw10k_s{step}_raw5_test80_h10'
raw=Path(os.getenv('PANDA_RAW5', ROOT/'datasets/raw_dataset5'))
read=lambda p:json.loads(p.read_bytes())
sha=lambda p:hashlib.sha256(p.read_bytes()).hexdigest()
layouts=('normal','swapped')

def locations(seed,layout):
    rng=np.random.default_rng(seed)
    for i in range(1000):
        a,b=[rng.uniform([.23,-.27],[.67,-.02]) for j in range(2)]
        if np.linalg.norm(a-b)>=.085:break
    if layout=='swapped':a,b=b,a
    return dict(red=a.tolist(),blue=b.tolist())

seeds=tuple(sorted(int(p.name[5:]) for p in raw.glob('seed_*') if p.is_dir()))
assert len(seeds)==80 and min(seeds)>=100 and len(set(seeds))==80

def get_inputs():
    import zipfile
    refs={}
    inventory=hashlib.sha256()
    assert len(list(raw.rglob('*.npz')))==4*len(seeds)
    for s in seeds:
        for l in layouts:
            for c in COLORS:
                f=raw/f'seed_{s:06d}/{l}/{c}.npz'
                with np.load(f,allow_pickle=False) as z:
                    assert z['task'].item()==f'Pick up the {c} cube and place it on the plate.'
                    assert int(z['seed'])==s and z['target_color'].item()==c and z['success'].item() and int(z['fps'])==15
                    state=z['state']
                    assert state.shape==z['action'].shape==(168,8)
                frames=[]
                with zipfile.ZipFile(f) as archive:
                    inventory.update(str((s,l,c,[(i.filename,i.CRC,i.file_size) for i in archive.infolist()])).encode())
                    for k in ('front','wrist'):
                        with archive.open(k+'.npy') as stream:
                            assert np.lib.format.read_magic(stream)==(1,0)
                            shape,fortran,dtype=np.lib.format.read_array_header_1_0(stream)
                            assert shape==(168,256,256,3) and not fortran and dtype==np.uint8
                            frames.append(np.frombuffer(stream.read(256*256*3),np.uint8).reshape(shape[1:]))
                refs[l,s,c]=(np.stack(frames),state[0].tolist())
            a,b=[refs[l,s,c] for c in COLORS]
            assert a[1]==b[1],(l,s)
            compare(refs,l,s,'red',b[0],b[1])
        assert not np.array_equal(refs['normal',s,'red'][0],refs['swapped',s,'red'][0])
    global data_digest
    data_digest=inventory.hexdigest()
    return refs

def compare(refs,l,s,c,pixels,state):
    target,reference=refs[l,s,c]
    assert state==reference
    e=np.abs(pixels.astype(np.int16)-target)
    if e.max()!=0:
        if l!='normal' or s!=100 or e[1].max() or e.max()>2 or e[0].mean()>.015:
            raise ValueError(f'Initial inputs differ: {l} {s} {c} {e.max()} {e.mean()}')
        print('First render difference',l,s,c,e.max(),e[0].mean(),flush=True)
    return dict(front_max=int(e[0].max()),wrist_max=int(e[1].max()),front_mean=float(e[0].mean()),wrist_mean=float(e[1].mean()))

def run(refs):
    logs=out/'sessions'/str(time.time_ns())
    logs.mkdir(parents=True)
    gpu=int(os.environ['EVAL_GPU'])
    assert gpu in (0,1,3,4,5,6,7)
    cmd=(f'cd {SERVER} && source scripts/pi0_g1_env.sh {gpu} >&2 && test "$G1_BUDGET" -ge 6800 '
         f'&& unset JAX_COMPILATION_CACHE_DIR && export RAW_EVAL_STEP={step} RAW_STAGED=0 XLA_PYTHON_CLIENT_PREALLOCATE=true JAX_ENABLE_COMPILATION_CACHE=false CUDA_CACHE_DISABLE=1 '
         'TMPDIR=/tmp XLA_FLAGS="--xla_gpu_autotune_level=0" && exec python -B -u scripts/raw10k_eval_policy.py')
    print('RUN',cmd,flush=True)
    with worker("linux-server",cmd,logs) as (policy,model),ExitStack() as vm:
        assert model['manifest_sha256']=='f6c8faaf2040ea0db0e819af14448eb5f71e007d2e3f3e380a521be01c30f6e3'
        assert model['weight_sha256']=='8f368c69e60dc3333552f956ba255c69059d3804b05120db5f2965b96a061f07'
        assert not model['staged']
        assert model['step']==step and model['stats_sha256']=='5cd24aa23c6effea7c0d4ee30736ff755a01000591a8550244ab41daac2e8c2b'
        assert model['gpu_index']==gpu and model['action_horizon']==50 and model['flow_steps']==10
        assert model['checkpoint']==SERVER+f'/outputs/panda_pi0_g3_raw10k/checkpoints/{step:06d}'
        for f,h in model['source_sha256'].items():
            assert sha((ROOT if f=='panda_inference.py' else ROOT/'scripts')/f)==h
        write_json(logs/'model.json',model)
        print('READY',model['checkpoint'],gpu,'flow steps',model['flow_steps'],flush=True)
        sim=None
        for l in layouts:
            d=out/l
            d.mkdir(exist_ok=True)
            tasks=[dict(id=f'seed_{s:06d}_{c}',scene_seed=s,target_color=c,
                instruction=f'Pick up the {c} cube and place it on the plate.') for s in seeds for c in COLORS]
            rows=[]
            for t in tasks:
                s,c,k=t['scene_seed'],t['target_color'],t['id']
                dest=d/k
                if not dest.exists():
                    for attempt in range(3):
                        tmp=logs/str(time.time_ns())
                        tmp.mkdir()
                        if sim is None:
                            sim,env=vm.enter_context(worker('my_vm',f'{VM}/.venv/bin/python -B -u {VM}/scripts/panda_sim.py',tmp))
                            assert env['source_sha256']['panda_sim.py']==sha(ROOT/'scripts/panda_sim.py')
                        pf=d/'protocol.json'
                        proto=dict(mode='raw10k-raw5-test80',source='raw_dataset5',split='test',data_sha256=data_digest,layout=l,model=model,sim=env,trials=tasks,steps=168,
                            execute_steps_before_replan=10,noise_seed='42 + observation_step',initial_xy={str(i):locations(i,l) for i in seeds},
                            script_sha256=sha(Path(__file__)),controller_sha256=sha(ROOT/'run_closed_loop.py'),
                            success='env.check_success(target) after step 168')
                        if pf.exists():
                            prev=read(pf)
                            assert all(prev[key]==proto[key] for key in proto if key!='model')
                            assert prev['model']['weight_sha256']==model['weight_sha256']
                        else:write_json(pf,proto)
                        def checked(req):
                            if req['op']!='reset':return sim(req)
                            pos=locations(s,l)
                            packet=sim(dict(req,initial_xy=pos))
                            assert all(packet['initial']['cubes'][a][:2]==pos[a] for a in COLORS)
                            blob=base64.b64decode(packet['obs']['rgb'])
                            pixels=np.frombuffer(zlib.decompress(blob),np.uint8).reshape(2,256,256,3)
                            compare(refs,l,s,c,pixels,packet['obs']['state'])
                            if c=='blue' and blob!=(d/f'seed_{s:06d}_red/000.rgb.z').read_bytes():
                                raise ValueError('Initial inputs differ within layout')
                            print('RESET verified',l,k,flush=True)
                            return packet
                        try:
                            def predict(req):
                                response=policy(req)
                                if req['step']==0:print('FIRST ACTION CHUNK',l,k,flush=True)
                                return response
                            row=episode(checked,predict,t,10,tmp,env['plate'])
                            (tmp/k).rename(dest)
                            break
                        except ValueError as e:
                            if 'Initial inputs differ' not in str(e) or attempt==2:raise
                            print('RESET',str(e),flush=True)
                            vm.close();sim=None
                    print(l,len(rows)+1,k,'touch lift place wrong wrong_plate',*[int(v) for v in
                        (row['lift'][c]['touched'],row['lift'][c]['grasp_lift'],row['success'],row['wrong_grasp'],row['wrong_on_plate'])],flush=True)
                row=read(dest/'result.json')
                assert all(row[a]==v for a,v in t.items()) and row['steps']==168
                rows.append(row)
                write_json(d/'summary.json',dict(metrics=summary(rows),trials=rows))
            audit(d)
            analyze(d)
            print('VERIFIED',l,summary(rows),flush=True)
    score_test(refs)
    print('DONE',flush=True)

import csv,math,statistics
def score_test(refs):

    data={}
    report={'seeds':list(seeds),'source':'raw_dataset5', 'split':'test', 'step':step}
    for layout in layouts:
        d=out/layout
        audit(d)
        info=read(d/'audit.json')
        assert info['trace_verified'] and info['queries']==34*len(seeds) and info['steps']==336*len(seeds)
        report[layout]=info
        record=read(d/'summary.json')
        proto=read(d/'protocol.json')
        assert proto['split']=='test' and proto['model']['step']==step and proto['layout']==layout
        assert proto['execute_steps_before_replan']==10 and proto['steps']==168
        for field in ('checkpoint','weight_sha256','stats_sha256','manifest_sha256'):
            assert report.setdefault(field,proto['model'][field])==proto['model'][field]
        for trial in record['trials']:
            c,s=trial['target_color'],trial['scene_seed']
            other='blue' if c=='red' else 'red'
            root=d/trial['id']
            start=read(root/'initial.json')
            frames=read(root/'trace.json')
            pixels=np.frombuffer(zlib.decompress((root/'000.rgb.z').read_bytes()),np.uint8).reshape(2,256,256,3)
            compare(refs,layout,s,c,pixels,start['state'])
            if layout=='swapped':
                initial=read(out/'normal'/trial['id']/'initial.json')
                assert all(start['cubes'][x]==initial['cubes'][y] for x,y in [(c,other),(other,c)])
            def distance(i,obj):
                return round(math.dist(frames[i]['tcp'][:2],start['cubes'][obj][:2])*1000,3)
            close=next((k for k,f in enumerate(frames) if f['ctrl'][7]<=127.5),None)
            g=np.asarray([f['raw'][7] for f in frames])
            clips=np.abs(g-np.clip(g,0,1))
            data[layout,s,c]=dict(layout=layout,seed=s,color=c,touch=trial['lift'][c]['touched'],
                lifted=trial['lift'][c]['grasp_lift'],placed=trial['success'],wrong_lift=trial['wrong_grasp'],
                wrong_plate=trial['wrong_on_plate'],target_nearer_at52=distance(51,c)<distance(51,other),
                nearer_at_close=(close is not None and distance(close,c)<distance(close,other)),
                target_mm_at52=distance(51,c),close_step=close+1 if close is not None else None,
                close_error_mm=distance(close,c) if close is not None else None,
                max_lift_mm=trial['lift'][c]['peak_rise_mm'],gripper_clips=int((clips>0).sum()),
                gripper_over_005=int((clips>.05).sum()),max_clip=float(clips.max()),
                joint_clips=trial['joint_clipped_steps'])
    assert len(data)==4*len(seeds)
    save_report(out,report,data,seeds)

def save_report(out,report,data,seeds):
    assert set(data)=={(l,s,c) for l in layouts for s in seeds for c in COLORS}
    rows=[data[l,s,c] for s in seeds for l in layouts for c in COLORS]
    def count(group):
        keys=['touch','lifted','placed','wrong_lift','wrong_plate','target_nearer_at52','nearer_at_close',
              'gripper_clips','gripper_over_005','joint_clips']
        errors=[r['close_error_mm'] for r in group if r['close_error_mm'] is not None]
        return dict(n=len(group),**{k:sum(r[k] for r in group) for k in keys},
            closed=len(errors),median_close_mm=statistics.median(errors) if errors else None)
    report['groups']={'total':count(rows)}
    for k in (*layouts,*COLORS):
        report['groups'][k]=count([r for r in rows if k in (r['layout'],r['color'])])
    report['both_colors']=sum(all(data[l,s,c]['placed'] for c in COLORS) for l in layouts for s in seeds)
    report['both_layouts']=sum(all(data[l,s,c]['placed'] for l in layouts) for c in COLORS for s in seeds)
    report['all_four']=sum(all(data[l,s,c]['placed'] for l in layouts for c in COLORS) for s in seeds)
    with (out/'trials.csv').open('w',encoding='utf-8-sig',newline='') as f:
        w=csv.DictWriter(f,fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)
    write_json(out/'evaluation.json',report)
    print(report['groups'],report['both_colors'],report['both_layouts'],report['all_four'])


if __name__=='__main__':
    refs=get_inputs()
    print('Verified 320 source files',flush=True)
    tries=0
    while True:
        before=len(list(out.glob('*/seed_*/result.json')))
        try:
            run(refs)
            break
        except (OSError,RuntimeError) as e:
            if 'Error:' in str(e) or 'Traceback' in str(e) or 'quota exceeded' in str(e):raise
            if not any(z in str(e) for z in ('closed.','Connection reset','Broken pipe','Errno 22','Errno 32','server not responding','Connection timed out')):raise
            tries=tries+1 if before==len(list(out.glob('*/seed_*/result.json'))) else 1
            if tries>3:raise
            print('RETRY',str(e)[-350:],flush=True)
            time.sleep(tries*6)
