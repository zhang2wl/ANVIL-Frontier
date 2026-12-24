"""Fully integrated trilinear bricks on a Cartesian grid of unit cubes."""

from itertools import product
from operator import index

import numpy as np
from scipy.sparse import coo_matrix


_CORNERS = np.array(list(product((0, 1), repeat=3)))


def _element(nu):
    """Unit Young's modulus. The reference cell is [0,1]^3."""
    if not -1.0 < nu < 0.5:
        raise ValueError("nu must lie strictly between -1 and 0.5")
    mu = 0.5 / (1 + nu)
    lam = 2 * mu * nu / (1 - 2 * nu)
    ke = np.zeros((8, 3, 8, 3))
    points = 0.5 + np.array([-1., 1.]) / np.sqrt(12.)
    for q in product(points, repeat=3):
        factors = np.where(_CORNERS, q, 1 - np.asarray(q))
        # Each derivative replaces one linear factor by its slope.
        g = (2 * _CORNERS - 1) * factors[:, [1, 2, 0]] * factors[:, [2, 0, 1]]
        outer = np.einsum("ai,bj->aibj", g, g)
        dot = np.einsum("ab,ij->aibj", g @ g.T, np.eye(3))
        # lambda div(u) div(v) + 2 mu eps(u):eps(v), weight (1/2)^3.
        ke += (lam * outer + mu * (dot + outer.transpose(0, 3, 2, 1))) / 8
    return ke.reshape(24, 24)


def _assemble(nx, ny, nz, E, nu):
    """Return the unconstrained stiffness, forces and coordinates."""
    dims = tuple(map(index, (nx, ny, nz)))
    if min(dims) < 1:
        raise ValueError("each direction must have at least one element")
    ke = _element(float(nu))
    shape = tuple(n + 1 for n in dims)
    xyz = np.indices(shape, dtype=float).reshape(3, -1).T
    cells = np.indices(dims).reshape(3, -1).T
    if callable(E):
        moduli = np.fromiter((E(*cell) for cell in cells), dtype=float, count=len(cells))
    else:
        moduli = np.full(len(cells), float(E))
    if not np.all(np.isfinite(moduli) & (moduli > 0)):
        raise ValueError("each Young's modulus must be finite and positive")

    strides = np.array([shape[1] * shape[2], shape[2], 1])
    nodes = (cells @ strides)[:, None] + _CORNERS @ strides
    dofs = (3 * nodes[:, :, None] + np.arange(3)).reshape(-1, 24)
    rows, cols = np.broadcast_arrays(dofs[:, :, None], dofs[:, None, :])
    values = moduli[:, None, None] * ke
    K = coo_matrix((values.ravel(), (rows.ravel(), cols.ravel())),
                   shape=(xyz.size, xyz.size)).tocsr()
    K = (K + K.T) * 0.5  # Remove roundoff from summing shared entries.
    b = np.zeros(xyz.size)
    b.reshape(-1, 3)[xyz[:, 0] == nx, 2] = -1. / strides[0]
    return K, b, xyz


def build(nx, ny, nz, E=1., nu=.3):
    """Build an nx by ny by nz cantilever, clamped on the x=0 plane.

    E is a positive scalar or E(i,j,k) on zero-based element indices.
    The x=nx face shares a unit load equally among its nodes in -z.
    Return float64 (CSR stiffness, force vector, [nfree,3] coordinates).
    Nodes use lexicographic (x,y,z) order, with (ux,uy,uz) at each node.
    """
    K, b, xyz = _assemble(nx, ny, nz, E, nu)
    fixed = (ny + 1) * (nz + 1)
    start = 3 * fixed
    return K[start:, start:], b[start:], xyz[fixed:]
