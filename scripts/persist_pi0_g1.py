"""Move only our freshly created temporary cache into persistent project storage."""
from prepare_pi0_g1 import *
import time
features=read(DATA/'features.json')
for rec in features['episodes']:
    if 'staging' not in rec:continue
    src=Path(rec['staging'])
    dest=DATA/f"vision_{rec['episode']:02d}.npy"
    assert src.name==dest.name and src.parent.parent==Path('/dev/shm') and src.parent.name.startswith('panda_g1_')
    if not dest.exists():
        tmp=dest.with_suffix('.copy')
        shutil.copyfile(src,tmp)
        assert digest(tmp)==rec['sha256']
        tmp.replace(dest)
    assert digest(dest)==rec['sha256']
    # The trainer can keep its open mmap after unlink. The permanent copy stays on disk.
    if src.is_file() and src.owner()==dest.owner() and digest(src)==rec['sha256']:
        src.unlink()
    print('PERSIST',dest.name,flush=True)
print('PERSISTED',len(features['episodes']))
