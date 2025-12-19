"""
Critic network (value function) for PPO algorithm.

This module implements the value network that estimates V(s) - the expected
cumulative reward from state s.
"""
import jax
import jax.numpy as jnp
import equinox as eqx
import chex
from typing import Tuple


class Critic(eqx.Module):
    """
    Critic network (value function) for state value estimation.
    
    Estimates V(s) - expected cumulative reward from state s.
    
    Architecture:
        Input (obs_dim) → Dense(128) → ReLU → Dense(64) → ReLU → Dense(1)
    
    Attributes:
        layers: List of linear layers
    """
    
    layers: list
    
    def __init__(
        self,
        obs_dim: int = 39,
        hidden_sizes: Tuple[int, ...] = (128, 64),
        key: chex.PRNGKey = None,
    ):
        """
        Initialize Critic network.
        
        Args:
            obs_dim: Dimension of observation space (default: 39 for RobotaxiEnv)
            hidden_sizes: Sizes of hidden layers (default: (128, 64))
            key: JAX PRNG key for weight initialization
        """
        if key is None:
            key = jax.random.PRNGKey(0)
        
        keys = jax.random.split(key, len(hidden_sizes) + 1)
        
        # Build layers
        layers = []
        in_dim = obs_dim
        
        # Hidden layers
        for i, hidden_size in enumerate(hidden_sizes):
            layers.append(eqx.nn.Linear(in_dim, hidden_size, key=keys[i]))
            layers.append(jax.nn.relu)
            in_dim = hidden_size
        
        # Output layer (value estimation)
        layers.append(eqx.nn.Linear(in_dim, 1, key=keys[-1]))
        
        self.layers = layers
    
    def __call__(self, obs: chex.Array) -> chex.Scalar:
        """
        Forward pass: compute state value V(s).
        
        Args:
            obs: Observation vector of shape (obs_dim,) or batch (batch_size, obs_dim)
            
        Returns:
            Value estimate (scalar) or batch of values (batch_size,)
        """
        x = obs
        for layer in self.layers:
            x = layer(x)
        # Squeeze to remove last dimension if it's 1
        return jnp.squeeze(x, axis=-1)


