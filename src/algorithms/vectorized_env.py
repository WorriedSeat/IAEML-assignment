"""
Vectorized environment for parallel execution of multiple environments.

This module implements parallel environment execution using jax.vmap
for efficient batch processing.
"""
import jax
import jax.numpy as jnp
import chex
from typing import Tuple, List
from functools import partial


class VectorizedEnv:
    """
    Vectorized environment wrapper for parallel execution.
    
    Runs N environments in parallel. Uses manual batching for reset
    and vmap for step operations.
    
    Attributes:
        env_class: Environment class (e.g., RobotaxiEnv)
        env_params: Environment parameters (shared across all envs)
        init_states: Initial states for each environment (list)
        n_envs: Number of parallel environments
    """
    
    def __init__(
        self,
        env_class,
        env_params,
        init_states: List,
        n_envs: int,
    ):
        """
        Initialize vectorized environment.
        
        Args:
            env_class: Environment class with reset and step methods
            env_params: Environment parameters (shared across all envs)
            init_states: List of initial states, one per environment
            n_envs: Number of parallel environments
        """
        self.env_class = env_class
        self.env_params = env_params
        self.init_states = init_states
        self.n_envs = n_envs
    
    def reset(self, key: chex.PRNGKey) -> Tuple[chex.Array, List]:
        """
        Reset all environments.
        
        Args:
            key: JAX PRNG key (will be split for each env)
            
        Returns:
            Tuple of (observations, states):
                - observations: Array of shape (n_envs, obs_dim)
                - states: List of states for each env
        """
        # Split key for each environment
        keys = jax.random.split(key, self.n_envs)
        
        # Reset each environment
        observations_list = []
        states_list = []
        for i, env_key in enumerate(keys):
            obs, state = self.env_class.reset(env_key, self.env_params, self.init_states[i])
            obs_vec = obs.as_vector() if hasattr(obs, 'as_vector') else obs
            observations_list.append(obs_vec)
            states_list.append(state)
        
        # Stack observations
        observations = jnp.stack(observations_list)
        
        return observations, states_list
    
    def step(
        self, key: chex.PRNGKey, states: List, actions: chex.Array
    ) -> Tuple[chex.Array, List, chex.Array, chex.Array, List]:
        """
        Step all environments forward.
        
        Args:
            key: JAX PRNG key (will be split for each env)
            states: List of current states for each environment
            actions: Actions for each environment, shape (n_envs, action_dim)
            
        Returns:
            Tuple of (observations, new_states, rewards, dones, infos):
                - observations: Array of shape (n_envs, obs_dim)
                - new_states: List of new states for each env
                - rewards: Rewards array of shape (n_envs,)
                - dones: Done flags array of shape (n_envs,)
                - infos: List of info dicts for each env
        """
        # Split key for each environment
        keys = jax.random.split(key, self.n_envs)
        
        # Step each environment
        observations_list = []
        new_states_list = []
        rewards_list = []
        dones_list = []
        infos_list = []
        
        for i, env_key in enumerate(keys):
            obs, new_state, reward, done, info = self.env_class.step(
                env_key, states[i], actions[i], self.env_params
            )
            obs_vec = obs.as_vector() if hasattr(obs, 'as_vector') else obs
            observations_list.append(obs_vec)
            new_states_list.append(new_state)
            rewards_list.append(reward)
            dones_list.append(done)
            infos_list.append(info)
        
        # Stack arrays
        observations = jnp.stack(observations_list)
        rewards = jnp.stack(rewards_list)
        dones = jnp.stack(dones_list)
        
        return observations, new_states_list, rewards, dones, infos_list
