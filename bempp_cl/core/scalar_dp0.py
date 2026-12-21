"""Scalar Duffy integration for affine piecewise constants."""
import numpy as np
from numba import njit, prange, get_num_threads


def assemble_dp0(descriptor, domain, dual, *arrays):
    """Use the original rules with G(r) = exp(beta*r)/(4*pi*r)."""
    kind = descriptor.kernel_type
    for prefix in ("laplace_", "modified_helmholtz_", "helmholtz_"):
        if kind.startswith(prefix):
            break
    else:
        return None
    side = {"single_layer": 0, "double_layer": -1, "adjoint_double_layer": 1}.get(kind[len(prefix):])
    if side is None:
        return None
    beta = 0.
    if prefix == "helmholtz_":
        beta = 1j * complex(*descriptor.options)
    elif prefix == "modified_helmholtz_":
        beta = -float(np.real(descriptor.options[0]))
    grid = domain.grid
    base = np.ascontiguousarray(grid.vertices[:, grid.elements[0]].T)
    signs = dual.normal_multipliers if side == 1 else domain.normal_multipliers
    result = np.empty(len(arrays[3]), dtype=np.asarray(beta).dtype)
    _integrate(get_num_threads(), base, grid.jacobians, grid.integration_elements, grid.normals, signs, side, beta, result, *arrays)
    return result


@njit(parallel=True, cache=True)
def _integrate(workers, base, J, jac, normals, signs, side, beta, result, test, trial, weights, rows, cols, ti, si, wi, count):
    # Duffy rules are grouped by cost. Distribute consecutive blocks
    # cyclically so each worker gets a similar mixture of rule lengths.
    for worker in prange(workers):
        for start in range(16 * worker, len(rows), 16 * workers):
            for pair in range(start, min(start + 16, len(rows))):
                t, s = rows[pair], cols[pair]
                # A displacement within one flat triangle is orthogonal to its normal.
                if side and t == s:
                    result[pair] = 0
                    continue
                h = t if side == 1 else s
                dx = base[t, 0] - base[s, 0]
                dy = base[t, 1] - base[s, 1]
                dz = base[t, 2] - base[s, 2]
                total = 0. * beta
                for j in range(count[pair]):
                    u, v = test[0, ti[pair]+j], test[1, ti[pair]+j]
                    a, b = trial[0, si[pair]+j], trial[1, si[pair]+j]
                    x = dx + (J[t, 0, 0]*u+J[t, 0, 1]*v) - (J[s, 0, 0]*a+J[s, 0, 1]*b)
                    y = dy + (J[t, 1, 0]*u+J[t, 1, 1]*v) - (J[s, 1, 0]*a+J[s, 1, 1]*b)
                    z = dz + (J[t, 2, 0]*u+J[t, 2, 1]*v) - (J[s, 2, 0]*a+J[s, 2, 1]*b)
                    r = np.sqrt(x*x+y*y+z*z)
                    inv = 1./r
                    term = weights[wi[pair]+j] * inv
                    value = term * np.exp(beta*r) if beta != 0 else term
                    if side:
                        dot = x*normals[h, 0] + y*normals[h, 1] + z*normals[h, 2]
                        value *= (beta*r - 1.) * (dot*inv*inv)
                    total += value
                if side:
                    total *= side * signs[h]
                result[pair] = total * (jac[t]*jac[s]/(4*np.pi))
