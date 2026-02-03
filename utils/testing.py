"""Correctness testing utilities for kernel implementations."""

import numpy as np


# Default tolerances per dtype
DEFAULT_ATOL = {
    "float16": 1e-2,
    "bfloat16": 1e-2,
    "float32": 1e-5,
    "float64": 1e-10,
}

DEFAULT_RTOL = {
    "float16": 1e-2,
    "bfloat16": 1e-2,
    "float32": 1e-5,
    "float64": 1e-10,
}


def to_numpy(x) -> np.ndarray:
    """Convert a jax or torch tensor to numpy."""
    if hasattr(x, "detach"):  # torch
        return x.detach().cpu().numpy()
    if hasattr(x, "addressable_data"):  # jax
        return np.asarray(x)
    return np.asarray(x)


def _get_dtype_name(x) -> str:
    dtype = getattr(x, "dtype", None)
    if dtype is None:
        return "float32"
    return str(dtype).replace("torch.", "").replace("jax.", "")


def check_correctness(
    reference_output,
    test_output,
    *,
    atol: float | None = None,
    rtol: float | None = None,
    name: str = "",
) -> tuple[bool, str]:
    """Compare test output against reference.

    Returns:
        (passed, message) tuple.
    """
    ref_np = to_numpy(reference_output)
    test_np = to_numpy(test_output)

    dtype_name = _get_dtype_name(reference_output)
    if atol is None:
        atol = DEFAULT_ATOL.get(dtype_name, 1e-5)
    if rtol is None:
        rtol = DEFAULT_RTOL.get(dtype_name, 1e-5)

    if ref_np.shape != test_np.shape:
        return False, f"{name}: shape mismatch: {ref_np.shape} vs {test_np.shape}"

    if not np.allclose(ref_np, test_np, atol=atol, rtol=rtol):
        abs_diff = np.abs(ref_np - test_np)
        max_diff = np.max(abs_diff)
        mean_diff = np.mean(abs_diff)
        return False, (
            f"{name}: max_diff={max_diff:.2e}, mean_diff={mean_diff:.2e} "
            f"(atol={atol:.0e}, rtol={rtol:.0e})"
        )

    return True, f"{name}: PASS"
