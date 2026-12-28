"""Run one live pi0 trial in the Ubuntu VM desktop, using the raw5 evaluation protocol."""
import argparse
import json
import re
import subprocess
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from run_closed_loop import ROOT, SERVER, VM, SSH, episode, worker


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--seed', type=int, default=100)
    parser.add_argument('--color', choices=['red', 'blue'], default='red')
    parser.add_argument('--layout', choices=['normal', 'swapped'], default='normal')
    parser.add_argument('--display', default=':0')
    parser.add_argument('--gpu', type=int, choices=[1,3,4,5,6,7], default=3)
    parser.add_argument('--check-only', action='store_true', help='Only check local trial selection')
    args = parser.parse_args()
    if not re.fullmatch(r':\d+(?:\.\d+)?', args.display):
        parser.error('Expected DISPLAY such as :0 or :1')
    base = ROOT / 'reports/closed_loop/pi0_raw10k_s6000_raw5_test80_h10' / args.layout
    proto = json.loads((base / 'protocol.json').read_bytes())
    trial = next((t for t in proto['trials'] if t['scene_seed'] == args.seed
                  and t['target_color'] == args.color), None)
    if not trial:
        parser.error('Seed absent from raw_dataset5')
    xy = proto['initial_xy'][str(args.seed)]
    print(trial['id'], args.layout, trial['instruction'], proto['model']['checkpoint'], flush=True)
    if args.check_only:
        return
    logs = ROOT / 'reports/live_pi0' / str(time.time_ns())
    logs.mkdir(parents=True)
    print('Logs:', logs, flush=True)
    remote = subprocess.check_output([str(SSH), '-o', 'ConnectTimeout=10', 'my_vm',
        'mktemp /tmp/pi0viewer.XXXXXXXXXX'], text=True).strip()
    if not re.fullmatch(r'/tmp/pi0viewer\.[a-zA-Z0-9]+', remote):
        raise RuntimeError('Unexpected remote temporary path')
    subprocess.run([str(SSH.with_name('scp.exe')), str(Path(__file__).with_name('viewer_worker.py')),
                    'my_vm:' + remote], check=True)
    sim_cmd = (f'cd {VM} && export DISPLAY={args.display} && '
               f'exec .venv/bin/python -B -u {remote}')
    policy_cmd = (f'cd {SERVER} && source scripts/pi0_g1_env.sh {args.gpu} >&2 && '
                  'test "$G1_BUDGET" -ge 6800 && unset JAX_COMPILATION_CACHE_DIR && '
                  'export RAW_EVAL_STEP=6000 RAW_STAGED=0 XLA_PYTHON_CLIENT_PREALLOCATE=true '
                  'JAX_ENABLE_COMPILATION_CACHE=false CUDA_CACHE_DISABLE=1 TMPDIR=/tmp '
                  'XLA_FLAGS=--xla_gpu_autotune_level=0 && exec python -B -u scripts/raw10k_eval_policy.py')
    with worker('my_vm', sim_cmd, logs) as (sim, env):
        if env['source_sha256']['panda_sim.py'] != proto['sim']['source_sha256']['panda_sim.py']:
            raise RuntimeError('VM worker differs from the evaluated version')
        print('Viewer ready. Loading pi0...', flush=True)
        with worker('linux-server', policy_cmd, logs) as (policy, model):
            for key in ('checkpoint', 'weight_sha256', 'stats_sha256'):
                if model[key] != proto['model'][key]:
                    raise RuntimeError('Different model: ' + key)
            def live(req):
                if req['op'] == 'reset':
                    req = dict(req, initial_xy=xy)
                packet = sim(req)
                print('Step', packet['step'], '/ 168', flush=True)
                return packet
            result = episode(live, policy, trial, 10, logs, env['plate'])
            print('Success:', result['success'], flush=True)
            time.sleep(3)


if __name__ == '__main__':
    main()
