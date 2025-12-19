"""
Utility functions for PPO training.
"""
import jax
import jax.numpy as jnp
import chex
from typing import Tuple


def normalize(array: chex.Array, epsilon: float = 1e-8) -> chex.Array:
    """
    Normalize array to zero mean and unit variance.
    
    Args:
        array: Array to normalize
        epsilon: Small value to prevent division by zero
        
    Returns:
        Normalized array
    """
    mean = jnp.mean(array)
    std = jnp.std(array)
    return (array - mean) / (std + epsilon)


def discount_cumsum(rewards: chex.Array, gamma: float) -> chex.Array:
    """
    Compute discounted cumulative sum of rewards.
    
    Returns G_t = r_t + γ*r_{t+1} + γ^2*r_{t+2} + ...
    
    Args:
        rewards: Array of rewards of shape (n_steps,)
        gamma: Discount factor
        
    Returns:
        Discounted returns of shape (n_steps,)
    """
    def _discount(carry, x):
        return carry * gamma + x, carry * gamma + x
    
    _, returns = jax.lax.scan(_discount, 0.0, rewards, reverse=True)
    return returns


def split_into_batches(
    data: chex.Array, batch_size: int, key: chex.PRNGKey = None
) -> list:
    """
    Split data into batches.
    
    Args:
        data: Data array of shape (n_samples, ...)
        batch_size: Size of each batch
        key: Optional PRNG key for shuffling (if None, no shuffle)
        
    Returns:
        List of batches
    """
    n_samples = data.shape[0]
    
    if key is not None:
        indices = jax.random.permutation(key, n_samples)
        data = data[indices]
    
    batches = []
    for i in range(0, n_samples, batch_size):
        batch = data[i : i + batch_size]
        batches.append(batch)
    
    return batches


def flatten_first_two_dims(array: chex.Array) -> chex.Array:
    """
    Flatten first two dimensions of array.
    
    Useful for converting (n_steps, n_envs, ...) to (n_steps * n_envs, ...)
    
    Args:
        array: Array of shape (dim1, dim2, ...)
        
    Returns:
        Flattened array of shape (dim1 * dim2, ...)
    """
    shape = array.shape
    new_shape = (shape[0] * shape[1],) + shape[2:]
    return array.reshape(new_shape)


def unflatten_first_dim(array: chex.Array, first_dim: int, second_dim: int) -> chex.Array:
    """
    Unflatten first dimension into two dimensions.
    
    Inverse of flatten_first_two_dims.
    
    Args:
        array: Array of shape (first_dim * second_dim, ...)
        first_dim: First dimension size
        second_dim: Second dimension size
        
    Returns:
        Unflattened array of shape (first_dim, second_dim, ...)
    """
    shape = array.shape
    new_shape = (first_dim, second_dim) + shape[1:]
    return array.reshape(new_shape)


