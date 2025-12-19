"""
Actor network (policy) for PPO algorithm.

This module implements the policy network that outputs action distributions
for continuous action spaces in the RobotaxiEnv.
"""
import jax
import jax.numpy as jnp
import equinox as eqx
import chex
from typing import Tuple


class Actor(eqx.Module):
    """
    Actor network (policy) for continuous action space.
    
    Outputs a Gaussian policy with learnable mean and standard deviation.
    Actions are: [acceleration, steering_angle]
    
    Architecture:
        Input (obs_dim) → Dense(128) → ReLU → Dense(64) → ReLU → Dense(2) → Tanh
    
    Attributes:
        layers: List of linear layers
        log_std: Learnable log standard deviation for action distribution
    """
    
    layers: list
    log_std: chex.Array
    
    def __init__(
        self,
        obs_dim: int = 39,
        hidden_sizes: Tuple[int, ...] = (128, 64),
        action_dim: int = 2,
        key: chex.PRNGKey = None,
        log_std_init: float = -0.5,
    ):
        """
        Initialize Actor network.
        
        Args:
            obs_dim: Dimension of observation space (default: 39 for RobotaxiEnv)
            hidden_sizes: Sizes of hidden layers (default: (128, 64))
            action_dim: Dimension of action space (default: 2 for [accel, steering])
            key: JAX PRNG key for weight initialization
            log_std_init: Initial value for log standard deviation
        """
        if key is None:
            key = jax.random.PRNGKey(0)
        
        keys = jax.random.split(key, len(hidden_sizes) + 2)
        
        # Build layers
        layers = []
        in_dim = obs_dim
        
        # Hidden layers
        for i, hidden_size in enumerate(hidden_sizes):
            layers.append(eqx.nn.Linear(in_dim, hidden_size, key=keys[i]))
            layers.append(jax.nn.relu)
            in_dim = hidden_size
        
        # Output layer (mean of action distribution)
        layers.append(eqx.nn.Linear(in_dim, action_dim, key=keys[-2]))
        layers.append(jnp.tanh)  # Tanh to bound actions to [-1, 1]
        
        self.layers = layers
        
        # Learnable log standard deviation
        self.log_std = jnp.ones(action_dim) * log_std_init
    
    def __call__(self, obs: chex.Array) -> chex.Array:
        """
        Forward pass: compute mean action.
        
        Args:
            obs: Observation vector of shape (obs_dim,)
            
        Returns:
            Mean action vector of shape (action_dim,) in range [-1, 1]
        """
        x = obs
        for layer in self.layers:
            x = layer(x)
        return x
    
    def sample(
        self, obs: chex.Array, key: chex.PRNGKey
    ) -> Tuple[chex.Array, chex.Array]:
        """
        Sample action from policy distribution.
        
        Uses Gaussian distribution: action ~ N(mean(obs), exp(log_std))
        
        Args:
            obs: Observation vector of shape (obs_dim,)
            key: JAX PRNG key for sampling
            
        Returns:
            Tuple of (action, log_prob):
                - action: Sampled action of shape (action_dim,)
                - log_prob: Log probability of sampled action
        """
        mean = self(obs)
        std = jnp.exp(self.log_std)
        
        # Sample from normal distribution
        noise = jax.random.normal(key, shape=mean.shape)
        action = mean + std * noise
        
        # Compute log probability
        log_prob = self.log_prob(obs, action)
        
        return action, log_prob
    
    def log_prob(self, obs: chex.Array, action: chex.Array) -> chex.Array:
        """
        Compute log probability of action under policy.
        
        Args:
            obs: Observation vector of shape (obs_dim,)
            action: Action vector of shape (action_dim,)
            
        Returns:
            Log probability (scalar)
        """
        mean = self(obs)
        std = jnp.exp(self.log_std)
        
        # Log probability of Gaussian distribution
        # log p(a|s) = -0.5 * sum((a - μ)^2 / σ^2 + log(2πσ^2))
        diff = action - mean
        log_prob = -0.5 * (
            jnp.sum((diff / std) ** 2)
            + jnp.sum(2 * self.log_std)
            + action.shape[0] * jnp.log(2 * jnp.pi)
        )
        
        return log_prob
    
    def entropy(self, obs: chex.Array) -> chex.Scalar:
        """
        Compute entropy of policy distribution.
        
        Entropy of Gaussian: H = 0.5 * sum(log(2πeσ^2))
        
        Args:
            obs: Observation vector (unused but kept for interface consistency)
            
        Returns:
            Entropy (scalar)
        """
        std = jnp.exp(self.log_std)
        entropy = 0.5 * jnp.sum(jnp.log(2 * jnp.pi * jnp.e * std ** 2))
        return entropy


