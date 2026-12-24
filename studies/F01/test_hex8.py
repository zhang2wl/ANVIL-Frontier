"""Run with python -m unittest -v test_hex8 from this directory."""

import unittest
from itertools import product

import numpy as np
from numpy.testing import assert_allclose, assert_array_equal
from scipy.sparse import isspmatrix_csr
from scipy.sparse.linalg import spsolve

if __package__:
    from .hex8 import _assemble, build
else:
    from hex8 import _assemble, build


class TestHex8(unittest.TestCase):
    def test_rigid_modes(self):
        K, _, xyz = _assemble(1, 1, 1, 1., .3)
        for axis in np.eye(3):
            for motion in (np.tile(axis, (8, 1)), np.cross(axis, xyz)):
                assert_allclose(K @ motion.ravel(), 0., atol=1e-14)
        eig = np.linalg.eigvalsh(K.toarray())
        assert_allclose(eig[:6], 0., atol=1e-14)
        self.assertGreater(eig[6], 1e-5)

    def test_trilinear_energy(self):
        # u=(xyz,0,0) gives nonuniform strain. Each squared derivative
        # integrates to 1/9, which distinguishes full from one-point quadrature.
        E, nu = 2.5, .19
        mu = E / (2 * (1 + nu))
        lam = E * nu / ((1 + nu) * (1 - 2 * nu))
        K, _, xyz = build(1, 1, 1, E, nu)
        u = np.zeros(K.shape[0])
        u[::3] = np.prod(xyz, axis=1)
        assert_allclose(.5 * u @ (K @ u), (lam + 4*mu)/18, rtol=1e-13)

    def test_affine_patch_and_energy(self):
        dims = (3, 2, 2)
        nu = .24
        A = np.array([[.1, -.2, .5], [.4, .8, -.1], [.3, .2, -.3]])
        eps = (A + A.T) / 2
        density = (np.sum(eps**2) + nu * np.trace(eps)**2 / (1 - 2*nu)) / (2*(1 + nu))
        for E in (2., lambda i, j, k: 1 + i + 2*j + 3*k):
            K, _, xyz = _assemble(*dims, E, nu)
            u = (xyz @ A.T + [.8, .4, -.6]).ravel()
            f = K @ u
            if callable(E):
                total_E = sum(E(*ijk) for ijk in product(*map(range, dims)))
            else:
                total_E = E * np.prod(dims)
                interior = np.all((xyz > 0) & (xyz < dims), axis=1)
                assert_allclose(f.reshape(-1, 3)[interior], 0., atol=1e-13)
            assert_allclose(.5 * u @ f, total_E * density, rtol=1e-13)

    def test_cantilever(self):
        dims = (4, 2, 1)
        E = lambda i, j, k: 2. + i + 2*j + 3*k
        K, b, xyz = build(*dims, E=E)
        self.assertTrue(isspmatrix_csr(K))
        self.assertEqual(K.shape, (72, 72))
        self.assertEqual(xyz.shape, (24, 3))
        for a in (K, b, xyz):
            self.assertEqual(a.dtype, np.float64)
        self.assertTrue(np.all(xyz[:, 0] > 0))
        expected = np.zeros_like(xyz)
        expected[xyz[:, 0] == 4, 2] = -1./6
        assert_array_equal(b, expected.ravel())
        self.assertEqual((K - K.T).nnz, 0)
        np.linalg.cholesky(K.toarray())

        full, load, points = _assemble(*dims, E, .3)
        free = points[:, 0] > 0
        assert_array_equal(points[free], xyz)
        u = np.zeros_like(points)
        u[free] = spsolve(K, b).reshape(-1, 3)
        reaction = (full @ u.ravel() - load).reshape(-1, 3)
        assert_allclose(reaction[free], 0., atol=1e-12)
        support = reaction[~free]
        assert_allclose(support.sum(axis=0), [0, 0, 1], atol=1e-12)
        moment = np.cross(points[~free], support).sum(axis=0)
        assert_allclose(moment, [1, -4, 0], atol=1e-12)

    def test_invalid_inputs(self):
        for kwargs in (dict(E=0.), dict(E=lambda *c: np.nan), dict(nu=.5), dict(nu=-1.)):
            with self.assertRaises(ValueError):
                build(1, 1, 1, **kwargs)
        with self.assertRaises(ValueError):
            build(1, 0, 1)


if __name__ == "__main__":
    unittest.main()
