"""
PPO (Proximal Policy Optimization) algorithm implementation.

This module implements the PPO algorithm including:
- Generalized Advantage Estimation (GAE)
- PPO clipped surrogate objective
- Value loss
- Advantage normalization
"""
import jax
import jax.numpy as jnp
import chex
from functools import partial
from typing import Tuple

from algorithms.utils import normalize


def compute_gae(
    rewards: chex.Array,
    values: chex.Array,
    dones: chex.Array,
    next_value: chex.Array,
    gamma: float = 0.99,
    gae_lambda: float = 0.95,
) -> Tuple[chex.Array, chex.Array]:
    """
    Compute Generalized Advantage Estimation (GAE).
    
    GAE combines n-step returns with exponential weighting:
        δ_t = r_t + γ*V(s_{t+1})*(1-done_t) - V(s_t)
        A_t = δ_t + (γ*λ)*A_{t+1}*(1-done_t)
    
    Args:
        rewards: Rewards array of shape (n_steps, n_envs)
        values: Value estimates array of shape (n_steps, n_envs)
        dones: Done flags array of shape (n_steps, n_envs)
        next_value: Value estimate for next state after last step (n_envs,)
        gamma: Discount factor
        gae_lambda: GAE lambda parameter
        
    Returns:
        Tuple of (advantages, returns):
            - advantages: GAE advantages of shape (n_steps, n_envs)
            - returns: Discounted returns of shape (n_steps, n_envs)
    """
    # Append next_value to values for bootstrapping
    values_with_next = jnp.concatenate([values, next_value[None, :]], axis=0)
    
    advantages = jnp.zeros_like(rewards)
    last_gae = jnp.zeros(rewards.shape[1])  # One per environment
    
    # Compute GAE backwards through time using scan
    def _gae_step(carry, xs):
        last_gae = carry
        reward, value, done, next_val = xs
        
        # TD error: δ_t = r_t + γ*V(s_{t+1})*(1-done_t) - V(s_t)
        delta = reward + gamma * next_val * (1 - done) - value
        
        # GAE: A_t = δ_t + (γ*λ)*A_{t+1}*(1-done_t)
        gae = delta + gamma * gae_lambda * last_gae * (1 - done)
        
        return gae, gae
    
    # Reverse the arrays for scan
    n_steps = rewards.shape[0]
    rewards_rev = rewards[::-1]
    values_rev = values[::-1]
    dones_rev = dones[::-1]
    values_next_rev = values_with_next[1:][::-1]
    
    # Scan backwards
    _, advantages_rev = jax.lax.scan(
        _gae_step,
        last_gae,
        (rewards_rev, values_rev, dones_rev, values_next_rev),
    )
    
    # Reverse back
    advantages = advantages_rev[::-1]
    
    # Returns = advantages + values
    returns = advantages + values
    
    return advantages, returns


@jax.jit
def normalize_advantages(advantages: chex.Array, epsilon: float = 1e-8) -> chex.Array:
    """
    Normalize advantages to zero mean and unit variance.
    
    This stabilizes PPO training.
    
    Args:
        advantages: Advantages array
        epsilon: Small value to prevent division by zero
        
    Returns:
        Normalized advantages
    """
    return normalize(advantages, epsilon)


@jax.jit
def ppo_policy_loss(
    old_log_probs: chex.Array,
    new_log_probs: chex.Array,
    advantages: chex.Array,
    clip_epsilon: float = 0.2,
) -> chex.Scalar:
    """
    Compute PPO clipped surrogate objective for policy loss.
    
    PPO uses clipped surrogate objective to prevent large policy updates:
        ratio = exp(new_log_prob - old_log_prob)
        L_clip = min(ratio * A, clip(ratio, 1-ε, 1+ε) * A)
        L_policy = -E[L_clip]
    
    Args:
        old_log_probs: Log probabilities from old policy (n_samples,)
        new_log_probs: Log probabilities from new policy (n_samples,)
        advantages: Advantages (n_samples,)
        clip_epsilon: Clipping parameter ε (default: 0.2)
        
    Returns:
        Policy loss (scalar)
    """
    # Compute ratio: π_new(a|s) / π_old(a|s) = exp(log_prob_new - log_prob_old)
    ratio = jnp.exp(new_log_probs - old_log_probs)
    
    # Clipped surrogate objective
    clipped_ratio = jnp.clip(ratio, 1.0 - clip_epsilon, 1.0 + clip_epsilon)
    loss_clipped = jnp.minimum(ratio * advantages, clipped_ratio * advantages)
    
    # Negative because we maximize (so we minimize negative)
    policy_loss = -jnp.mean(loss_clipped)
    
    return policy_loss


@jax.jit
def ppo_value_loss(values: chex.Array, returns: chex.Array) -> chex.Scalar:
    """
    Compute value function loss (MSE).
    
    L_value = E[(V(s) - returns)^2]
    
    Args:
        values: Value predictions (n_samples,)
        returns: Target returns (n_samples,)
        
    Returns:
        Value loss (scalar)
    """
    value_loss = jnp.mean((values - returns) ** 2)
    return value_loss


@jax.jit
def ppo_entropy_bonus(entropy: chex.Array) -> chex.Scalar:
    """
    Compute entropy bonus (to be added to loss, so we return negative).
    
    Higher entropy encourages exploration.
    In loss: L_total = L_policy + c_v*L_value - c_e*H(π)
    So we return entropy to subtract from loss.
    
    Args:
        entropy: Entropy values (n_samples,)
        
    Returns:
        Mean entropy (scalar)
    """
    return jnp.mean(entropy)


@jax.jit
def compute_ppo_loss(
    old_log_probs: chex.Array,
    new_log_probs: chex.Array,
    values: chex.Array,
    returns: chex.Array,
    advantages: chex.Array,
    entropy: chex.Array,
    clip_epsilon: float = 0.2,
    value_coeff: float = 0.5,
    entropy_coeff: float = 0.01,
) -> Tuple[chex.Scalar, chex.Scalar, chex.Scalar]:
    """
    Compute total PPO loss with all components.
    
    L_total = L_policy + c_v*L_value - c_e*H(π)
    
    Args:
        old_log_probs: Log probabilities from old policy
        new_log_probs: Log probabilities from new policy
        values: Value predictions
        returns: Target returns
        advantages: Advantages (should be normalized)
        entropy: Entropy of policy
        clip_epsilon: PPO clipping parameter
        value_coeff: Weight for value loss
        entropy_coeff: Weight for entropy bonus
        
    Returns:
        Tuple of (total_loss, policy_loss, value_loss):
            - total_loss: Combined loss
            - policy_loss: Policy loss component
            - value_loss: Value loss component
    """
    policy_loss = ppo_policy_loss(old_log_probs, new_log_probs, advantages, clip_epsilon)
    value_loss = ppo_value_loss(values, returns)
    entropy_bonus = ppo_entropy_bonus(entropy)
    
    total_loss = policy_loss + value_coeff * value_loss - entropy_coeff * entropy_bonus
    
    return total_loss, policy_loss, value_loss

