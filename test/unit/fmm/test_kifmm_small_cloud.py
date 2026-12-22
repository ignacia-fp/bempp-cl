"""Small native clouds must never allocate root-only FFT output buffers."""
import numpy as np
import pytest


@pytest.mark.parametrize('mode', ['laplace', 'helmholtz', 'modified_helmholtz'])
@pytest.mark.parametrize('tree', [{'ncrit': 150}, {'ncrit': 0, 'depth': 1}])
def test_small_cloud_scalar_batch_reuse_matches_direct(mode, tree):
    from bempp_cl.api.fmm.kifmm import KifmmInterface, _load_kifmm_library
    if _load_kifmm_library(raise_on_error=False) is None:
        pytest.skip('native KiFMM library is not installed')
    rng = np.random.default_rng(812)
    points = rng.normal(size=(32, 3))
    x = rng.normal(size=(32, 6)) + 1j*rng.normal(size=(32, 6))
    distances = np.linalg.norm(points[:, None]-points[None, :], axis=2)
    np.fill_diagonal(distances, np.inf)
    matrix = 1/(4*np.pi*distances)
    parameters = dict(tree)
    if mode != 'laplace':
        parameters['wavenumber'] = 2.3
        exponent = 2.3j if mode == 'helmholtz' else -2.3
        matrix = matrix*np.exp(exponent*np.where(np.isinf(distances), 0, distances))
    fmm = KifmmInterface(points, points, mode=mode, expansion_order=4,
                         prune_empty=True, **parameters)
    assert fmm._tree_depth == 1 and fmm._tree_ncrit == 0
    # Exercise pointer restoration between batch and scalar applications.
    for _ in range(2):
        batch = fmm.evaluate_batch(x.T, apply_singular_correction=False).T
        scalar = fmm.evaluate_values(x[:, 0], apply_singular_correction=False)
        np.testing.assert_allclose(batch, matrix@x, rtol=5e-12, atol=5e-12)
        np.testing.assert_allclose(scalar, batch[:, 0], rtol=5e-12, atol=5e-12)


@pytest.mark.parametrize('parameters', [{'ncrit': 0, 'depth': 0}, {'ncrit': -1}, {'ncrit': 1.5}])
def test_invalid_tree_parameters_fail_before_native_allocation(parameters):
    from bempp_cl.api.fmm.kifmm import KifmmInterface, _load_kifmm_library
    if _load_kifmm_library(raise_on_error=False) is None:
        pytest.skip('native KiFMM library is not installed')
    points = np.random.default_rng(1).normal(size=(8, 3))
    with pytest.raises(ValueError):
        KifmmInterface(points, points, mode='laplace', **parameters)
