"""Re-run the F01.001 tests and experiments with bounded CPU settings."""
from pathlib import Path
import sys
import os
import subprocess
import json
import math

ROOT = Path(__file__).resolve().parent
STUDY = ROOT / 'studies/F01'
env = os.environ.copy()
for var in ("OPENBLAS_NUM_THREADS","OMP_NUM_THREADS","MKL_NUM_THREADS","BLIS_NUM_THREADS"):
    env[var] = "1"
env.pop("PYTHONOPTIMIZE", None)

def run(*args):
    return subprocess.run([sys.executable, '-B', *args], cwd=STUDY, env=env,
                          timeout=150, check=True, stdout=subprocess.PIPE).stdout

def verify(doc):
    assert doc['study'] == 'F01.001'
    cases = doc['cases']
    assert [(c['contrast'], c['dims']) for c in cases] == [
        (k, d) for k in [1,1000] for d in [[8,3,3],[16,7,7],[24,11,11]]]
    for case in cases:
        x,y,z = case['dims']
        assert case['free_dof'] == 3*x*(y+1)*(z+1)
        assert 0 <= case['reference_rr'] <= 1e-8
        tip = case['reference_tip']
        assert math.isfinite(tip) and tip < 0
        arms = case['arms']
        assert set(arms) == {'J','T3','R6','N6'}
        for name,s in arms.items():
            history = s['true_rr_history']
            assert 0 < len(history) == s['steps'] <= 500
            assert all(math.isfinite(t) and t>=0 for t in history)
            assert history[-1] == s['true_rr'] and min(history) == s['min_rr']
            err = abs(s['mean_tip']-tip)/abs(tip)
            assert math.isclose(err, s['tip_rel_err'], abs_tol=1e-16)
            assert s['info']==0 and s['true_rr']<=1e-8 and err<=1e-5 and s['passed']
            assert s['coarse_dim'] == case['free_dof']//192 * dict(J=0,T3=3,R6=6,N6=6)[name]
            assert s['coarse_bytes'] == 8 * s['coarse_dim']**2
        hit = 5*arms['R6']['steps'] <= 4*min(arms[a]['steps'] for a in ('T3','N6'))
        assert case['verdict'] == ('HIT' if hit else 'MISS')
    return cases

def main():
    if not __debug__:
        raise RuntimeError('Do not disable assertions.')
    frozen = json.loads((ROOT / 'records/F01.001.json').read_text())
    old = verify(frozen)
    run('-m', 'unittest', '-v', 'test_hex8', 'test_screen')
    new = json.loads(run('screen.py'))
    rows = verify(new)
    for a,b in zip(old,rows):
        assert math.isclose(a['reference_tip'],b['reference_tip'],rel_tol=1e-8)
        assert a['verdict'] == b['verdict']
        for name,s in b['arms'].items():
            assert a['arms'][name]['steps'] == s['steps'], (a['dims'],a['contrast'],name,s['steps'])
        print(b['free_dof'],b['contrast'],b['verdict'],{k:v['steps'] for k,v in b['arms'].items()})
    print('PASS: all 24 arms passed and reproduced the recorded iteration counts and decisions.')
    if len(sys.argv) == 2:
        with open(sys.argv[1],'x') as out:
            json.dump(new,out,indent=2,allow_nan=False)
            out.write('\n')

if __name__ == '__main__':
    main()
