"""Naive vector addition — element-wise with explicit loop via vmap."""

import jax
import jax.numpy as jnp


from utils import register_impl


@register_impl("softmax", "naive", framework="jax")
def softmax_naive(a: jax.Array) -> jax.Array:
    a_max = jnp.max(a, axis=-1, keepdims=True)
    exps = jnp.exp(a-a_max)
    return exps/jnp.sum(exps, axis=-1, keepdims=True)
