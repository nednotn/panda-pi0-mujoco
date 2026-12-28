"""Deterministic G1 input cache: no training on other datasets; no vision augmentation."""
import hashlib,json,os,pathlib,shutil
from pathlib import Path
import numpy as np
from PIL import Image
ROOT=Path(__file__).resolve().parents[1]
DATA=ROOT/'datasets/panda_pi0_g1'
RAW=ROOT/'datasets/raw_dataset3'
SETUP=ROOT/'outputs/g1_setup'
BASE=ROOT/'models/openpi/openpi-assets/checkpoints/pi0_base/params'
MAN=ROOT/'datasets/panda_paired8_v1/manifest.json'
SHA='ea4b3b80fedcc39633df4140de590844a05b882af336aa80172644a780684979'
def read(p):return json.loads(p.read_bytes())
def digest(p):
    with p.open('rb') as f:return hashlib.file_digest(f,'sha256').hexdigest()
def save(p,x):
    tmp=p.with_suffix('.partial')
    tmp.write_text(json.dumps(x,indent=2,allow_nan=False)+'\n')
    tmp.replace(p)
def resize(img):
    assert img.shape==(256,256,3) and img.dtype==np.uint8
    return np.asarray(Image.fromarray(img).resize((224,224),Image.Resampling.BILINEAR))
def norm(x,stats,k):
    mean,std=[np.asarray(stats[k][key],np.float32) for key in ('mean','std')]
    return (x-mean)/std
def denorm(x,stats,k):
    mean,std=[np.asarray(stats[k][key],np.float32) for key in ('mean','std')]
    return x[...,:8]*std+mean
def batch_window(states,acts,ep,t):
    valid=np.arange(50)+t<168
    y=np.zeros((50,32),np.float32)
    y[valid,:8]=acts[ep,t:t+50]
    return np.pad(states[ep,t],(0,24)),y,valid
def prepare():
    assert digest(MAN)==SHA
    entries=read(MAN)['episodes']
    assert len(entries)==len(list(RAW.rglob('*.npz')))==32
    assert len({(e['seed'],e['layout'],e['color']) for e in entries})==32
    DATA.mkdir(exist_ok=True)
    if (DATA/'ready.json').exists():
        assert read(DATA/'ready.json')['manifest']==SHA
        print('Already ready');return
    states=[];actions=[]
    for i,e in enumerate(entries):
        assert e['index']==i
        f=RAW/e['path']
        assert digest(f)==e['sha256'],f
        with np.load(f,allow_pickle=False) as z:
            assert z['success'].item() and int(z['fps'])==15 and int(z['seed'])==e['seed']
            assert z['target_color'].item()==e['color'] and z['task'].item()==f"Pick up the {e['color']} cube and place it on the plate."
            s,a=z['state'],z['action']
            for x in (s,a):
                assert x.shape==(168,8) and x.dtype==np.float32 and np.isfinite(x).all()
                assert x[:,7].min()>=-1e-4 and x[:,7].max()<=1.0001
            states.append(s);actions.append(a)
            path=DATA/f'rgb_{i:02d}.npy'
            rgb=np.lib.format.open_memmap(path,mode='w+',dtype='u1',shape=(168,2,224,224,3))
            for j,k in enumerate(('front','wrist')):
                images=z[k];assert images.shape==(168,256,256,3)
                for t,im in enumerate(images):rgb[t,j]=resize(im)
                assert np.array_equal(rgb[0,j],resize(images[0]))
            rgb.flush();del rgb
        print('VERIFIED',i+1,e['path'],flush=True)
    s,a=np.stack(states),np.stack(actions)
    stats={}
    for k,x in (('state',s),('action',a)):
        stats[k]=dict(mean=x.astype(float).mean((0,1)).tolist(),std=np.maximum(x.astype(float).std((0,1)),1e-6).tolist())
        np.testing.assert_allclose(denorm(norm(x,stats,k),stats,k),x,atol=1e-6)
    sn,an=norm(s,stats,'state'),norm(a,stats,'action')
    for ep in range(32):
        for t in (0,51,118,119,167):
            st,y,mask=batch_window(sn,an,ep,t)
            assert mask.sum()==min(168-t,50) and mask[0] and not y[~mask].any() and not y[:,8:].any()
            np.testing.assert_allclose(denorm(y[mask],stats,'action'),a[ep,t:t+50],atol=1e-6)
            np.testing.assert_allclose(denorm(st,stats,'state'),s[ep,t],atol=1e-6)
    np.savez(DATA/'panda.npz',state=sn,action=an)
    save(DATA/'stats.json',stats)
    shutil.copyfile(MAN,DATA/'manifest.json')
    save(DATA/'ready.json',dict(manifest=SHA,episodes=32,frames=5376,stats_sha=digest(DATA/'stats.json'),
        panda_sha=digest(DATA/'panda.npz'),window_checks=160,terminal_valid=1,mask_padded_dimensions=24,
        cameras=['base_0_rgb','left_wrist_0_rgb'],masked_camera='right_wrist_0_rgb',normalization='training mean/std',action='absolute'))
    print('DATA_READY 32 x 168, 160 windows, roundtrip OK',flush=True)
if __name__=='__main__':prepare()
