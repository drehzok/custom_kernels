"""Benchmark configuration for vector_add."""

import jax
import jax.numpy as jnp


def make_input_jax(n):
    a = jax.random.normal(jax.random.PRNGKey(0), (n,), dtype=jnp.float32)
    b = jax.random.normal(jax.random.PRNGKey(1), (n,), dtype=jnp.float32)
    return (a, b)


def make_input_torch(n):
    import torch

    device = "cuda" if torch.cuda.is_available() else "cpu"
    a = torch.randn(n, dtype=torch.float32, device=device)
    b = torch.randn(n, dtype=torch.float32, device=device)
    return (a, b)


BENCHMARK_CONFIG = {
    "input_fns": {
        "jax": make_input_jax,
        "torch": make_input_torch,
    },
    "sizes": [1024, 4096, 16384, 65536, 262144, 1048576],
    "framework": "jax",
    "csv_path": "benchmarks/vector_add.csv",
}
