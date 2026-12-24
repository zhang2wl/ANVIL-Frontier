import unittest
import numpy as np
from screen import basis, preconditioner, judge, ARMS
from hex8 import build


class TestScreen(unittest.TestCase):
    def test_coverage(self):
        _,_,xyz = build(8,3,3)
        rot = np.cross([0., 0., 1.], xyz).ravel()
        for arm in ARMS[1:]:
            p = basis(xyz, arm)
            np.testing.assert_allclose((p.T@p).toarray(), np.eye(p.shape[1]), atol=1e-12)
            missing = np.linalg.norm(rot-p@(p.T@rot))/np.linalg.norm(rot)
            if arm=="R6":
                self.assertLess(missing,1e-12)
            else:
                self.assertGreater(missing,0.05)

    def test_spd(self):
        K,_,xyz = build(4,3,3,E=lambda i,j,k:1000 if j<1 else 1)
        for arm in ARMS:
            M,_ = preconditioner(K,xyz,arm)
            B = np.stack([M @ col for col in np.eye(K.shape[0])],axis=1)
            self.assertLess(np.linalg.norm(B-B.T),1e-10*np.linalg.norm(B))
            np.linalg.cholesky((B+B.T)/2)

    def test_gate(self):
        t = {a:dict(steps=100,passed=True) for a in ARMS}
        t["R6"]["steps"]=80
        self.assertEqual(judge(t),"HIT")
        t["N6"]["steps"]=99
        self.assertEqual(judge(t),"MISS")
        t["N6"]["passed"]=False
        self.assertEqual(judge(t),"INCONCLUSIVE")


if __name__=="__main__":
    unittest.main()
