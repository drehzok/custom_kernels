"""Reference vector addition using framework defaults."""

import jax
import jax.numpy as jnp

from utils import register_impl


@register_impl("vector_add", "reference", framework="jax")
def vector_add_jax(a: jax.Array, b: jax.Array) -> jax.Array:
    return a + b
