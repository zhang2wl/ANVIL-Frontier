"""Recompute F01.002 receipt coverage and frozen comparisons, without rerunning solves."""
import sys,json,math
from pathlib import Path
from itertools import product
from collections import Counter
p=Path(sys.argv[1])
m=json.loads((p/"manifest.json").read_text())
assert m["study"]=="F01.002" and m["frozen_sha"]=="2ce1e196822469506c5ccfc7589987d8d1add7c2"
expected=list(product(([16,7,7],[24,11,11]),(1,1000),("Z","Y","TX")))
arms_expected={"DIRECT","T3","R4Y","R5YZ","R6","N4","N5","ILU_GMRES"}
roll={c:{"primary":Counter(),"transfer":Counter()} for c in ("R4Y","R5YZ")}
counts=Counter()
for i,(dims,contrast,load) in enumerate(expected):
    row=json.loads((p/f"case_{i:02d}.json").read_text())
    a=row["arms"]
    assert (row["dims"],row["contrast"],row["load"],row["index"])==(dims,contrast,load,i)
    assert set(a)==arms_expected and set(row["order"])==arms_expected and len(row["order"])==8 and row["order"][0]=="DIRECT"
    assert row["free_dof"]==3*dims[0]*(dims[1]+1)*(dims[2]+1)
    ref=a["DIRECT"]
    for arm,v in a.items():
        counts["arms"]+=1
        if not v["passed"]:
            counts["failed"]+=1
            continue
        counts["passed"]+=1
        assert v["info"]==0 and v["stage"]=="finished"
        for key,limit in (("true_rr",1e-8),("energy_error",1e-6),("force_error",1e-6),("moment_error",1e-6)):
            assert 0<=v[key]<=limit
        assert math.isfinite(v["qoi"]) and v["qoi"]>0 and ref["passed"]
        if arm!="DIRECT":
            assert abs(v["qoi"]-ref["qoi"])/abs(ref["qoi"])<=1e-5
            assert 0<v["steps"]==len(v["history"])<=500
            assert all(math.isfinite(t) and t>=0 for t in v["history"])
            if arm!="ILU_GMRES":
                assert v["history_kind"]=="true_reduced_residual"
                assert math.isclose(v["history"][-1],v["true_rr"],rel_tol=1e-12,abs_tol=1e-17)
            else: assert v["history_kind"]=="preconditioned_recursive_residual"
        else: assert v["steps"] is None and not v["history"]
        assert v["peak_rss_kib"]>0 and v["visible_pc_bytes"]>0
        assert math.isclose(v["measured_total_s"],sum(v[t] for t in ("assembly_s","setup_s","solve_s","check_s")),rel_tol=1e-12)
    for c,k in (("R4Y",4),("R5YZ",5)):
        v,b,n=(a[x] for x in (c,"R6",f"N{k}"))
        if not all(z["passed"] for z in (v,b,n)):
            check={"hit":None,"retention":None,"structural":None}
        else:
            rs,ks,ns=b["steps"],v["steps"],n["steps"]
            structural=(v["coarse_dim"]*6==b["coarse_dim"]*k and v["coarse_bytes"]*36<=b["coarse_bytes"]*k*k)
            check={"hit":structural and 10*ks<=(12 if k==4 else 11)*rs and 20*ks<=17*ns,
                   "retention":4*ks<=5*rs,"structural":structural}
        assert check==row["verdict"][c]==m["rows"][i]["verdict"][c]
        choice=check["hit" if load=="Z" else "retention"]
        roll[c]["primary" if load=="Z" else "transfer"]["inconclusive" if choice is None else "hits" if choice else "misses"]+=1
for c,regimes in roll.items():
    for r,v in regimes.items(): assert all(v[k]==m["rollup"][c][r][k] for k in ("hits","misses","inconclusive"))
assert m["tests"]["returncode"]==0
print(dict(counts=counts,rollup=m["rollup"],status="PASS receipt consistency; not independent numerical review"))
