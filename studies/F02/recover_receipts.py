"""Only encode the unchanged F02 worker results that failed JSON serialization."""
import json,sys,numpy as np
from run import worker
case=int(sys.argv[1])
if case not in (1,2,3):raise ValueError('only preregistered missing IF_GMG receipts')
def native(v):
    if isinstance(v,np.generic):return v.item()
    raise TypeError(type(v).__name__)
r=worker(case,'IF_GMG')
r['recovery']='unchanged run.worker; JSON NumPy scalar conversion only'
print(json.dumps(r,default=native,allow_nan=False))
