"""
Actor-Critic model combining policy (Actor) and value function (Critic).

This module provides a unified interface for the Actor-Critic architecture
used in PPO algorithm.
"""
import jax
import jax.numpy as jnp
import equinox as eqx
import chex
from typing import Tuple
import optax
from functools import partial

from algorithms.policy import Actor
from algorithms.value import Critic


class ActorCritic(eqx.Module):
    """
    Actor-Critic model combining policy and value networks.
    
    This class provides a unified interface for:
    - Action selection (through Actor)
    - Value estimation (through Critic)
    - Model updates via separate optimizers
    
    Attributes:
        actor: Actor network (policy)
        critic: Critic network (value function)
        actor_optimizer_state: State of actor optimizer
        critic_optimizer_state: State of critic optimizer
    """
    
    actor: Actor
    critic: Critic
    actor_optimizer_state: optax.OptState
    critic_optimizer_state: optax.OptState
    
    def __init__(
        self,
        obs_dim: int = 39,
        action_dim: int = 2,
        hidden_sizes: Tuple[int, ...] = (128, 64),
        actor_lr: float = 3e-4,
        critic_lr: float = 3e-4,
        key: chex.PRNGKey = None,
    ):
        """
        Initialize Actor-Critic model.
        
        Args:
            obs_dim: Dimension of observation space
            action_dim: Dimension of action space
            hidden_sizes: Sizes of hidden layers for both networks
            actor_lr: Learning rate for actor optimizer
            critic_lr: Learning rate for critic optimizer
            key: JAX PRNG key for weight initialization
        """
        if key is None:
            key = jax.random.PRNGKey(0)
        
        actor_key, critic_key = jax.random.split(key)
        
        # Initialize networks
        self.actor = Actor(
            obs_dim=obs_dim,
            hidden_sizes=hidden_sizes,
            action_dim=action_dim,
            key=actor_key,
        )
        
        self.critic = Critic(
            obs_dim=obs_dim,
            hidden_sizes=hidden_sizes,
            key=critic_key,
        )
        
        # Initialize optimizers
        # Note: optimizer states will be initialized in training loop
        # We don't need them here as they're not part of the model
        self.actor_optimizer_state = None
        self.critic_optimizer_state = None
    
    def get_action(
        self, obs: chex.Array, key: chex.PRNGKey
    ) -> Tuple[chex.Array, chex.Array, chex.Array]:
        """
        Sample action from policy and compute value estimate.
        
        Args:
            obs: Observation vector of shape (obs_dim,)
            key: JAX PRNG key for sampling
            
        Returns:
            Tuple of (action, log_prob, value):
                - action: Sampled action
                - log_prob: Log probability of action
                - value: Value estimate V(s)
        """
        action, log_prob = self.actor.sample(obs, key)
        value = self.critic(obs)
        return action, log_prob, value
    
    def get_value(self, obs: chex.Array) -> chex.Scalar:
        """
        Get value estimate for observation.
        
        Args:
            obs: Observation vector
            
        Returns:
            Value estimate V(s)
        """
        return self.critic(obs)
    
    def get_log_prob(self, obs: chex.Array, action: chex.Array) -> chex.Array:
        """
        Get log probability of action under current policy.
        
        Args:
            obs: Observation vector
            action: Action vector
            
        Returns:
            Log probability
        """
        return self.actor.log_prob(obs, action)
    
    def get_entropy(self, obs: chex.Array) -> chex.Scalar:
        """
        Get entropy of policy distribution.
        
        Args:
            obs: Observation vector
            
        Returns:
            Entropy
        """
        return self.actor.entropy(obs)
    
    # Vectorized versions for batch processing (much faster!)
    def get_log_probs_batch(self, obs_batch: chex.Array, actions_batch: chex.Array) -> chex.Array:
        """
        Get log probabilities for a batch of observations and actions (vectorized).
        
        Args:
            obs_batch: Batch of observations (batch_size, obs_dim)
            actions_batch: Batch of actions (batch_size, action_dim)
            
        Returns:
            Log probabilities (batch_size,)
        """
        return jax.vmap(self.actor.log_prob)(obs_batch, actions_batch)
    
    def get_values_batch(self, obs_batch: chex.Array) -> chex.Array:
        """
        Get value estimates for a batch of observations (vectorized).
        
        Args:
            obs_batch: Batch of observations (batch_size, obs_dim)
            
        Returns:
            Value estimates (batch_size,)
        """
        return jax.vmap(self.critic)(obs_batch)
    
    def get_entropy_batch(self, obs_batch: chex.Array) -> chex.Array:
        """
        Get entropy for a batch of observations (vectorized).
        
        Args:
            obs_batch: Batch of observations (batch_size, obs_dim)
            
        Returns:
            Entropy values (batch_size,)
        """
        return jax.vmap(self.actor.entropy)(obs_batch)
