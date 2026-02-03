"""Benchmark vector addition implementations.

Run from repo root:
    python -m kernels.vector_add.bench
"""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

import jax
import jax.numpy as jnp

from utils import benchmark_kernel

import kernels.vector_add.reference  # noqa: F401
import kernels.vector_add.naive  # noqa: F401
# Uncomment when you have actual kernel implementations:
# import kernels.vector_add.pallas_gpu  # noqa: F401
# import kernels.vector_add.pallas_tpu  # noqa: F401
# import kernels.vector_add.triton_kernel  # noqa: F401


def make_input(n):
    key = jax.random.PRNGKey(0)
    a = jax.random.normal(key, (n,), dtype=jnp.float32)
    b = jax.random.normal(jax.random.PRNGKey(1), (n,), dtype=jnp.float32)
    return (a, b)


if __name__ == "__main__":
    benchmark_kernel(
        "vector_add",
        input_fn=make_input,
        sizes=[1024, 4096, 16384, 65536, 262144, 1048576],
        framework="jax",
        csv_path="benchmarks/vector_add.csv",
    )
