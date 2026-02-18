"""Benchmark configuration for softmax."""

import jax
import jax.numpy as jnp


def make_input(n):
    a = jax.random.normal(jax.random.PRNGKey(0), (n,), dtype=jnp.float32)
    return a


BENCHMARK_CONFIG = {
    "input_fn": make_input,
    "sizes": [1024, 4096, 16384, 65536, 262144, 1048576],
    "framework": "jax",
    "csv_path": "benchmarks/softmax.csv",
}

