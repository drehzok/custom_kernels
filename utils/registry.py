"""Registry for kernel implementations.

Usage:
    from utils import register_impl

    @register_impl("softmax", "reference", framework="jax")
    def softmax_ref(x):
        return jax.nn.softmax(x, axis=-1)

    @register_impl("softmax", "pallas_gpu", framework="jax", device="gpu")
    def softmax_pallas_gpu(x):
        ...
"""

from dataclasses import dataclass, field
from typing import Callable, Literal

Device = Literal["gpu", "tpu", "cpu"]
Framework = Literal["jax", "torch"]

BACKEND_DEVICE_MAP: dict[str, Device] = {
    "reference": "cpu",
    "naive": "cpu",
    "pallas_gpu": "gpu",
    "pallas_tpu": "tpu",
    "triton": "gpu",
    "cuda": "gpu",
}


@dataclass
class Implementation:
    kernel_name: str
    impl_name: str
    fn: Callable
    framework: Framework
    device: Device
    backend: str

    def __call__(self, *args, **kwargs):
        return self.fn(*args, **kwargs)


# Global registry: kernel_name -> list of implementations
_registry: dict[str, list[Implementation]] = {}


def register_impl(
    kernel_name: str,
    impl_name: str,
    *,
    framework: Framework = "jax",
    device: Device | None = None,
    backend: str | None = None,
) -> Callable:
    """Register a kernel implementation.

    Args:
        kernel_name: Name of the kernel (e.g. "softmax", "matmul").
        impl_name: Name of this implementation (e.g. "reference", "pallas_gpu", "triton").
        framework: "jax" or "torch".
        device: Target device. Inferred from impl_name if not given.
        backend: Backend identifier. Defaults to impl_name.
    """
    if device is None:
        device = BACKEND_DEVICE_MAP.get(impl_name, "gpu")
    if backend is None:
        backend = impl_name

    def decorator(fn: Callable) -> Callable:
        impl = Implementation(
            kernel_name=kernel_name,
            impl_name=impl_name,
            fn=fn,
            framework=framework,
            device=device,
            backend=backend,
        )
        _registry.setdefault(kernel_name, []).append(impl)
        return fn

    return decorator


def get_registry(kernel_name: str | None = None) -> dict[str, list[Implementation]]:
    """Get registered implementations.

    Args:
        kernel_name: If given, return only implementations for this kernel.

    Returns:
        Dict mapping kernel names to lists of implementations.
    """
    if kernel_name is not None:
        return {kernel_name: _registry.get(kernel_name, [])}
    return dict(_registry)


def get_impls(
    kernel_name: str,
    *,
    device: Device | None = None,
    framework: Framework | None = None,
) -> list[Implementation]:
    """Get implementations for a kernel, optionally filtered."""
    impls = _registry.get(kernel_name, [])
    if device is not None:
        impls = [i for i in impls if i.device == device or i.impl_name in ("reference", "naive")]
    if framework is not None:
        impls = [i for i in impls if i.framework == framework]
    return impls


def clear_registry():
    """Clear all registered implementations. Useful for testing."""
    _registry.clear()
