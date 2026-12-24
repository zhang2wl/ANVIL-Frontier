"""Receipt-only F02 analysis. No solver import/run; not independent review."""
import json,sys,math
from pathlib import Path
p=Path(sys.argv[1]); rec=Path(sys.argv[2])
arms=('AS','AS_R6','AS_A9','AS_N9','AS_C9','AS_G9','SA_R6','IF_GMG')
first=json.loads((p/'manifest.json').read_text())
all_first=[];all_received=[];rows=[];fails=[]
for i in range(6):
    original={a:json.loads((p/f'c{i}_{a}.json').read_text()) for a in arms}
    rs=dict(original);missing=[]
    for a,r in original.items():
        if 'error' in r:
            missing.append(a);fails.append(dict(index=i,arm=a,reason=r['error']))
            f=rec/f'c{i}_{a}.json'
            if f.exists():rs[a]=json.loads(f.read_text())
        else:all_first.append(r)
    for a,r in rs.items():
        if 'error' in r:continue
        assert len(r['trace'])==r['iterations'] and r['reason']=='converged'
        for g in [r['gate'],r['oracle']]:
            assert g['pass_gate'] and g['true_residual']<=1e-8 and g['qoi_error']<=1e-5
            assert max(g[k] for k in ['energy','force','moment'])<=1e-6
        assert not r['perturb']['pass_gate']
        if a.startswith('AS'):assert r['metrics']['pou_error']<=1e-12
        if 'local_qr_orth' in r['metrics']:assert max(r['metrics']['local_qr_orth'])<=1e-10
        if a=='AS_G9':assert max(max(x['eigen_residual']) for x in r['eigen'])<=1e-8
        assert r['counts']['pc']==r['iterations']
        all_received.append(r)
    c=rs['AS_C9'];k=c['iterations'];rr=rs['AS_R6']['iterations'];aa=rs['AS_A9']['iterations'];nn=rs['AS_N9']['iterations'];gg=rs['AS_G9']['iterations']
    if i<4:
        assert c['metrics']['traction_spread']<=1e-10 and c['metrics']['affine_traction_spread']>.1
    if i==4:assert abs(k-aa)<=max(1,math.ceil(.02*aa))
    assert c['coarse_rank']==rs['AS_A9']['coarse_rank']==rs['AS_N9']['coarse_rank']==rs['AS_G9']['coarse_rank']
    gate=dict(r6=100*k<=85*rr,affine=100*k<=90*aa,random=100*k<=90*nn,geneo=100*k<=110*gg)
    rows.append(dict(index=i,case=c['case'],N=c['N'],primary=i<4,first_missing=missing,matched_gate=gate,matched_joint=all(gate.values()),geneo_max_gate=100*k<=125*gg,
        iterations={a:r.get('iterations') for a,r in rs.items()},ranks={a:r.get('coarse_rank') for a,r in rs.items()},
        candidate_traction_spread=c['metrics']['traction_spread'],affine_traction_spread=c['metrics']['affine_traction_spread'],
        diagnostic_totals={a:sum(r[k] for k in ['assembly_s','setup_s','solve_s','acceptance_s']) for a,r in rs.items() if 'error' not in r}))
primary=rows[:4]
summary=dict(first_numeric_passes=len(all_first),first_expected=48,first_missing=len(fails),supplemental_numeric_passes=len(all_received)-len(all_first),
    matched_primary_hits=sum(r['matched_joint'] for r in primary),first_joint_verdict='INCONCLUSIVE_MANDATORY_CONTROL_RECEIPTS_MISSING' if any(r['first_missing'] for r in primary) else 'SEE_MATCHED_GATES',
    matched_hypothesis='NEGATIVE' if sum(r['matched_joint'] for r in primary)<3 or not all(r['geneo_max_gate'] for r in primary) else 'HIT',
    received_max_metrics={k:max(r['gate'][k] for r in all_received) for k in ['true_residual','qoi_error','energy','force','moment']},
    max_geneo_residual=max(max(z['eigen_residual']) for r in all_received for z in r['eigen']),first_wall_s=first['wall_s'],rows=rows)
print(json.dumps(summary,indent=2,allow_nan=False))
