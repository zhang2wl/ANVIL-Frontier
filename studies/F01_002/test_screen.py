import unittest
import numpy as np
from scipy.sparse.linalg import spsolve
from solve import fixture,basis,pc,diagnostics,PCG_ARMS,WIDTH

class ScreenTest(unittest.TestCase):
    def test_algebra_and_spd(self):
        _,K,_,xyz,start=fixture((4,3,3),1000,"Z")
        for arm in PCG_ARMS:
            pp=basis(xyz[start//3:],arm).toarray()
            self.assertEqual(pp.shape[1],WIDTH[arm])
            self.assertEqual(np.linalg.matrix_rank(pp),WIDTH[arm])
            np.testing.assert_allclose(pp.T@pp,np.eye(WIDTH[arm]),atol=1e-12)
            M,stats=pc(K,xyz[start//3:],arm)
            B=np.column_stack([M@c for c in np.eye(K.shape[0])])
            self.assertLess(np.linalg.norm(B-B.T),1e-10*np.linalg.norm(B))
            np.linalg.cholesky((B+B.T)*.5)
            self.assertEqual(stats["coarse_bytes"],8*WIDTH[arm]**2)
    def test_loads_and_negative_acceptance(self):
        for load in ("Z","Y","TX"):
            full,K,b,xyz,start=fixture((4,3,3),1000,load)
            x=spsolve(K,b[start:]); q=float(b[start:]@x)
            self.assertTrue(diagnostics(full,K,b,xyz,start,x,0,q)["passed"])
            self.assertFalse(diagnostics(full,K,b,xyz,start,np.zeros_like(x),0,q)["passed"])
            self.assertFalse(diagnostics(full,K,b,xyz,start,x*1.01,0,q)["passed"])
            net=b.reshape(-1,3).sum(axis=0)
            moment=np.cross(xyz,b.reshape(-1,3)).sum(axis=0)
            if load=="TX":
                np.testing.assert_allclose(net,[0,0,0],atol=1e-12)
                np.testing.assert_allclose(moment,[1,0,0],atol=1e-12)
            else:
                np.testing.assert_allclose(net,[0,-1,0] if load=="Y" else [0,0,-1],atol=1e-12)

if __name__=="__main__":
    unittest.main()
