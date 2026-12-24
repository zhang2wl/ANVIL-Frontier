"""Receipt-only verification: no solver invocation, not an independent replay."""
import json,sys,math,itertools
from pathlib import Path
p=Path(sys.argv[1]); manifest=json.loads((p/'manifest.json').read_text())
arms=('CSR','BSR','FACT_Q','REPEAT_Q')
all_rows=[]; cases=[]
for n,h in itertools.product((4,8,12),(0,1)):
    rows={a:json.loads((p/f'n{n}_h{h}_{a}.json').read_text()) for a in arms}
    if any('error' in r for r in rows.values()):
        cases.append(dict(n=n,h=h,missing_control=True));continue
    for a,r in rows.items():
        assert (r['n'],r['hetero'],r['arm'])==(n,bool(h),a)
        assert len(r['trace'])==r['iterations']
        assert r['trace'][-1][2]<=1e-8 and r['reason']=='converged'
        assert r['gate']['pass_gate'] and r['oracle']['pass_gate']
        for g in (r['gate'],r['oracle']):
            assert g['true_residual']<=1e-8 and g['qoi_error']<=1e-5
            assert max(g[k] for k in ('energy','force','moment'))<=1e-6
        assert r['parity_pass'] and max(max(v) for v in r['parity'].values())<=1e-10
        assert r['coarse_asymmetry']<=1e-10 and not r['perturbation']['pass_gate']
        if n==8 and h==1: assert max(r['wrong_restriction_relative'])>1e-8
        assert r['counts']['transfer_K']==(0 if a in ('CSR','BSR') else 2*r['iterations'])
        assert r['counts']['setup_K_vector_equiv']==r['m']*(2 if a in ('CSR','BSR') else 3)
        all_rows.append(r)
    baseline=min(rows[a]['transfer_bytes']+rows[a]['coarse_factor_bytes'] for a in ('CSR','BSR'))
    c=rows['REPEAT_Q']; z=c['transfer_bytes']+c['coarse_factor_bytes']+c['incremental_scratch_bytes']
    ratio=z/baseline; same=abs(c['iterations']-rows['CSR']['iterations'])<=max(1,math.ceil(.02*rows['CSR']['iterations']))
    times={a:sum(r[k] for k in ('assembly_s','setup_s','solve_s','acceptance_s')) for a,r in rows.items()}
    common=c['common_K_bytes']+c['common_J_bytes']
    cases.append(dict(n=n,h=h,primary=n!=4,N=c['N'],m=c['m'],baseline_bytes=baseline,candidate_bytes=z,ratio=ratio,including_common_ratio=(z+common)/(baseline+common),iterations={a:r['iterations'] for a,r in rows.items()},iteration_gate=same,ledger_gate=ratio<=.5,diagnostic_total_s=times,diagnostic_ratio_to_fastest_explicit=times['REPEAT_Q']/min(times['CSR'],times['BSR'])))
primary=[c for c in cases if c.get('primary')]
passing=sum(c['ledger_gate'] for c in primary)
verdict=len(primary)==4 and passing>=3 and all(c['ratio']<=.75 and c['iteration_gate'] for c in primary)
report=dict(verdict='STRUCTURAL_GATE_MET' if verdict else 'NOT_MET_OR_INCOMPLETE',numeric_accepted_arms=len(all_rows),primary_ledger_hits=passing,cases=cases,
            max_gate_metrics={k:max(r['gate'][k] for r in all_rows) for k in ('true_residual','qoi_error','energy','force','moment')},max_parity=max(max(max(v) for v in r['parity'].values()) for r in all_rows),wall_s=manifest['wall_s'])
print(json.dumps(report,indent=2,allow_nan=False))
