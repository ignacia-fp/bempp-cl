"""Unit tests for OpenCL kernel helpers."""

import bempp_cl.api
from bempp_cl.core import opencl_kernels


def test_auto_vector_width_falls_back_to_novec(monkeypatch):
    """Unsupported native vector widths should fall back to scalar kernels."""
    monkeypatch.setattr(bempp_cl.api, "VECTORIZATION_MODE", "auto")
    monkeypatch.setattr(opencl_kernels, "default_device", lambda device_type="cpu": object())
    monkeypatch.setattr(opencl_kernels, "get_native_vector_width", lambda device, precision: 2)

    assert opencl_kernels.get_vector_width("double") == 1
    assert opencl_kernels.get_vec_string("double") == "novec"
