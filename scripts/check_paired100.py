"""Audit raw_dataset4 with the source inventory and four demonstrations per seed."""
import io, sys, hashlib, random, json, time
from pathlib import Path
from concurrent.futures import ThreadPoolExecutor
import numpy as np
ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))
import panda_smolvla as p
NAME='panda_paired100_v1'
RAW=ROOT/'datasets/raw_dataset4'
DATA=ROOT/'datasets'/NAME
LOG=ROOT/'outputs'/(NAME+'_audit')
OUT=ROOT/'outputs'/NAME
SOURCE=LOG/'source.sha256'
LAYOUTS=('normal','swapped')
SHA='8f3eec439abb3f931884bf51a284799f7354bc1f7bb3ef9549b6c05cd4dcf7e2'
def inventory():
    p.require(p.digest(SOURCE)==SHA,'source list digest mismatch')
    hashes={line[66:]:line[:64] for line in SOURCE.read_text().splitlines()}
    expected={f'seed_{s:06d}/{l}/{c}.npz' for s in range(100) for l in LAYOUTS for c in p.COLORS}
    p.require(len(hashes)==400 and expected==set(hashes)=={f.relative_to(RAW).as_posix() for f in RAW.rglob('*.npz')},'file list')
    seeds=list(range(100))
    random.Random(42).shuffle(seeds)
    splits=dict(train=sorted(seeds[20:]),val=sorted(seeds[10:20]),test=sorted(seeds[:10]))
    prior=json.loads((ROOT/'outputs/panda_narrow100_v1/manifest.json').read_bytes())
    p.require(prior['splits']==splits,'split drift')
    episodes={}
    for split,ids in splits.items():
        rows=[]
        for s in ids:
            for l in LAYOUTS:
                for c in p.COLORS:
                    rel=f'seed_{s:06d}/{l}/{c}.npz'
                    rows.append(dict(index=len(rows),seed=s,layout=l,color=c,path=rel,sha256=hashes[rel]))
        episodes[split]=rows
    return dict(source='raw_dataset4',source_sha256=SHA,splits=splits,split_seed=42,episodes=episodes,frames_per_episode=p.T,fps=p.FPS,chunk=p.CHUNK,cameras=p.CAMS,action='absolute radians and gripper opening')
def episode(r):
    b=(RAW/r['path']).read_bytes()
    p.require(hashlib.sha256(b).hexdigest()==r['sha256'],r['path']+' SHA256 mismatch')
    e=p.read_episode(io.BytesIO(b),r['seed'],r['color'])
    p.require(e['task']==f"Pick up the {r['color']} cube and place it on the plate.",r['path']+' instruction mismatch')
    np.testing.assert_allclose(e['sim_times'],e['timestamps'],atol=.00201,rtol=0)
    return e
def check_group(records):
    s=records[0]['seed']
    first={};actions={};states={}
    for r in records:
        e=episode(r)
        k=r['layout'],r['color']
        first[k]=np.stack([e[cam][0] for cam in p.CAMS]).astype('int16')
        actions[k]=e['action'];states[k]=e['state']
        del e
    item={'seed':s}
    for l in LAYOUTS:
        for c in p.COLORS: np.testing.assert_array_equal(states[l,c][0],states['normal','red'][0])
        diff=np.abs(first[l,'red']-first[l,'blue'])
        item[l+'_max']=diff.max(axis=(1,2,3)).tolist()
        item[l+'_mean']=diff.mean(axis=(1,2,3)).tolist()
        p.require(diff.max()<=2 and max(item[l+'_mean'])<.03,f'unexpected pair image mismatch {item}')
        p.require(not np.array_equal(actions[l,'red'],actions[l,'blue']),f'no action difference {s} {l}')
    n,w=first['normal','blue'],first['swapped','blue']
    for a,b in [(0,2),(2,0)]:
        pixels=((n[...,a]-n[...,b]>40)&(w[...,b]-w[...,a]>40)).sum(axis=(1,2))
        item['swap_pixels_'+str(a)]=pixels.tolist()
        p.require(np.all(pixels>0),f'cannot confirm swap {item}')
    for a,b in [('red','blue'),('blue','red')]:
        np.testing.assert_array_equal(actions['normal',a],actions['swapped',b])
    return item
def main():
    m=inventory()
    rows=sum(m['episodes'].values(),[])
    groups=sorted([rows[i:i+4] for i in range(0,400,4)],key=lambda g:g[0]['seed'])
    checks=[];fail=[]
    with ThreadPoolExecutor(3) as pool:
        futures=[pool.submit(check_group,g) for g in groups]
        for i,f in enumerate(futures):
            try: checks.append(f.result())
            except Exception as e:
                fail.append([i,str(e)[:600]])
                print('FAIL',i,str(e)[:600],flush=True)
            if (i+1)%5==0: print(time.ctime(),'checked',i+1,'/100 errors',len(fail),flush=True)
    warnings=[i['seed'] for i in checks if any(i['normal_max']+i['swapped_max'])]
    report=dict(passed=not fail,sha256=SHA,checks=checks,errors=fail,first_frame_diff_seeds=warnings)
    p.dump(LOG/'raw_check.json',report)
    p.require(not fail,'raw check failed')
    p.dump(LOG/'manifest.json',m)
    print('PASS 400/400, frames=67200, small image discrepancies:',warnings,flush=True)
if __name__=='__main__': main()
