"""Reference element projection for scalar finite elements."""
import numpy as np
from scipy.sparse.linalg import LinearOperator


def scalar_point_map(space, points, weights):
    """Apply the shared reference basis without storing a COO block per triangle."""
    basis = np.ascontiguousarray(space.shapeset.evaluate(points)[0] * weights)
    nshape, nq = basis.shape
    ne = space.grid.number_of_elements
    count = space.number_of_support_elements
    support = None if count == ne else space.support_elements
    jac = space.grid.integration_elements if support is None else space.grid.integration_elements[support]
    # Localised DP spaces are already in element-major order on their support.
    gather = None if space.is_localised else space.map_to_localised_space
    if space.requires_dof_transformation:
        gather = space.dof_transformation if gather is None else (gather @ space.dof_transformation).tocsr()
    scatter = None if gather is None else gather.T
    block = max(1, 131072 // max(nq, nshape))

    def forward(x):
        x = np.asarray(x, dtype=np.result_type(x.dtype, np.float64)).reshape(-1)
        if gather is not None:
            x = gather @ x
        src = x.reshape(count, nshape)
        dest = np.empty((ne, nq), dtype=src.dtype)
        if support is not None:
            dest.fill(0)
        for i in range(0, count, block):
            sl = slice(i, i + block)
            rows = sl if support is None else support[sl]
            if nshape == 1:
                dest[rows] = (src[sl] * jac[sl, None]) * basis[0]
            else:
                dest[rows] = (src[sl] * jac[sl, None]) @ basis
        return dest.ravel()

    def backward(x):
        src = np.asarray(x, dtype=np.result_type(x.dtype, np.float64)).reshape(ne, nq)
        dest = np.empty((count, nshape), dtype=src.dtype)
        for i in range(0, count, block):
            sl = slice(i, i + block)
            rows = sl if support is None else support[sl]
            dest[sl] = (src[rows] @ basis.T) * jac[sl, None]
        return dest.ravel() if scatter is None else scatter @ dest.ravel()

    return _RealProjection((ne*nq, space.global_dof_count), forward, backward)


class _RealProjection(LinearOperator):
    """Real basis maps have identical transpose and adjoint, even for complex probes."""

    def __init__(self, shape, forward, backward):
        self._forward = forward
        self._backward = backward
        super().__init__(np.dtype(np.float64), shape)

    def _matvec(self, x):
        return self._forward(x)

    def _rmatvec(self, x):
        return self._backward(x)

    def _transpose(self):
        # Avoid conjugating two large complex vectors for every transpose.
        return _RealProjection(self.shape[::-1], self._backward, self._forward)

    _adjoint = _transpose
