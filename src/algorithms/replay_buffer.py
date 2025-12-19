"""
Replay buffer for storing trajectories during PPO training.

This module implements a buffer for storing experience tuples
collected from parallel environments.
"""
import jax
import jax.numpy as jnp
import chex
from typing import List, Tuple, Optional
from dataclasses import dataclass


@dataclass
class Trajectory:
    """
    Container for a single trajectory step.
    
    Attributes:
        observation: Observation vector
        action: Action vector
        reward: Reward scalar
        value: Value estimate scalar
        log_prob: Log probability of action
        done: Done flag
    """
    observation: chex.Array
    action: chex.Array
    reward: chex.Scalar
    value: chex.Scalar
    log_prob: chex.Scalar
    done: chex.Array


class ReplayBuffer:
    """
    Replay buffer for storing trajectories from parallel environments.
    
    Stores trajectories as arrays of shape (n_steps, n_envs, ...)
    for efficient batch processing.
    
    Attributes:
        observations: Array of observations (n_steps, n_envs, obs_dim)
        actions: Array of actions (n_steps, n_envs, action_dim)
        rewards: Array of rewards (n_steps, n_envs)
        values: Array of value estimates (n_steps, n_envs)
        log_probs: Array of log probabilities (n_steps, n_envs)
        dones: Array of done flags (n_steps, n_envs)
        n_steps: Number of steps stored
        n_envs: Number of parallel environments
        obs_dim: Observation dimension
        action_dim: Action dimension
    """
    
    def __init__(self, n_steps: int, n_envs: int, obs_dim: int, action_dim: int):
        """
        Initialize replay buffer.
        
        Args:
            n_steps: Number of steps to store
            n_envs: Number of parallel environments
            obs_dim: Observation dimension
            action_dim: Action dimension
        """
        self.n_steps = n_steps
        self.n_envs = n_envs
        self.obs_dim = obs_dim
        self.action_dim = action_dim
        
        # Initialize storage arrays
        self.observations = jnp.zeros((n_steps, n_envs, obs_dim), dtype=jnp.float32)
        self.actions = jnp.zeros((n_steps, n_envs, action_dim), dtype=jnp.float32)
        self.rewards = jnp.zeros((n_steps, n_envs), dtype=jnp.float32)
        self.values = jnp.zeros((n_steps, n_envs), dtype=jnp.float32)
        self.log_probs = jnp.zeros((n_steps, n_envs), dtype=jnp.float32)
        self.dones = jnp.zeros((n_steps, n_envs), dtype=jnp.bool_)
        
        self.current_step = 0
    
    def add(
        self,
        observations: chex.Array,
        actions: chex.Array,
        rewards: chex.Array,
        values: chex.Array,
        log_probs: chex.Array,
        dones: chex.Array,
    ):
        """
        Add a step of data to the buffer.
        
        Args:
            observations: Observations of shape (n_envs, obs_dim)
            actions: Actions of shape (n_envs, action_dim)
            rewards: Rewards of shape (n_envs,)
            values: Value estimates of shape (n_envs,)
            log_probs: Log probabilities of shape (n_envs,)
            dones: Done flags of shape (n_envs,)
        """
        if self.current_step < self.n_steps:
            self.observations = self.observations.at[self.current_step].set(observations)
            self.actions = self.actions.at[self.current_step].set(actions)
            self.rewards = self.rewards.at[self.current_step].set(rewards)
            self.values = self.values.at[self.current_step].set(values)
            self.log_probs = self.log_probs.at[self.current_step].set(log_probs)
            self.dones = self.dones.at[self.current_step].set(dones)
            self.current_step += 1
    
    def get_all(self) -> Tuple[chex.Array, chex.Array, chex.Array, chex.Array, chex.Array, chex.Array]:
        """
        Get all stored data.
        
        Returns:
            Tuple of (observations, actions, rewards, values, log_probs, dones)
            All arrays have shape (n_steps, n_envs, ...) or (n_steps, n_envs)
        """
        return (
            self.observations,
            self.actions,
            self.rewards,
            self.values,
            self.log_probs,
            self.dones,
        )
    
    def clear(self):
        """Clear the buffer."""
        self.current_step = 0
        self.observations = jnp.zeros_like(self.observations)
        self.actions = jnp.zeros_like(self.actions)
        self.rewards = jnp.zeros_like(self.rewards)
        self.values = jnp.zeros_like(self.values)
        self.log_probs = jnp.zeros_like(self.log_probs)
        self.dones = jnp.zeros_like(self.dones)


