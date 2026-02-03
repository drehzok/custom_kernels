"""Naive vector addition — element-wise with explicit loop via vmap."""

import jax
import jax.numpy as jnp

from utils import register_impl


@register_impl("vector_add", "naive", framework="jax")
def vector_add_naive(a: jax.Array, b: jax.Array) -> jax.Array:
    return jnp.add(a, b)
