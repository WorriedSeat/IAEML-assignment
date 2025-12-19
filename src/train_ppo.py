"""
Main training script for PPO algorithm.

This script sets up and runs PPO training with Actor-Critic architecture
on the RobotaxiEnv environment.
"""
import jax
import jax.numpy as jnp
import argparse
import os
import pickle
from pathlib import Path

import sys
sys.path.insert(0, os.path.join(os.path.dirname(__file__)))

import equinox as eqx
import optax

from env.robotaxi import RobotaxiEnv
from algorithms.actor_critic import ActorCritic
from algorithms.vectorized_env import VectorizedEnv
from algorithms.trainer import PPOTrainer
from algorithms.ppo import compute_gae, normalize_advantages, compute_ppo_loss
from algorithms.replay_buffer import ReplayBuffer
from algorithms.utils import flatten_first_two_dims


def parse_args():
    """Parse command line arguments."""
    parser = argparse.ArgumentParser(description='Train PPO agent on RobotaxiEnv')
    
    # Environment
    parser.add_argument('--map_id', type=int, default=1, help='Map ID (0, 1, or 2)')
    parser.add_argument('--n_envs', type=int, default=16, help='Number of parallel environments (increased for speed)')
    parser.add_argument('--max_steps', type=int, default=10000, help='Max steps per episode')
    
    # Training
    parser.add_argument('--n_iterations', type=int, default=1000, help='Number of training iterations')
    parser.add_argument('--n_steps', type=int, default=64, help='Steps per rollout (reduced for speed)')
    parser.add_argument('--n_update_epochs', type=int, default=2, help='Update epochs per iteration (reduced for speed)')
    parser.add_argument('--batch_size', type=int, default=128, help='Batch size for updates (increased for speed)')
    
    # PPO hyperparameters
    parser.add_argument('--gamma', type=float, default=0.99, help='Discount factor')
    parser.add_argument('--gae_lambda', type=float, default=0.95, help='GAE lambda')
    parser.add_argument('--clip_epsilon', type=float, default=0.2, help='PPO clip epsilon')
    parser.add_argument('--value_coeff', type=float, default=0.5, help='Value loss coefficient')
    parser.add_argument('--entropy_coeff', type=float, default=0.01, help='Entropy coefficient')
    
    # Network
    parser.add_argument('--actor_lr', type=float, default=3e-4, help='Actor learning rate')
    parser.add_argument('--critic_lr', type=float, default=3e-4, help='Critic learning rate')
    parser.add_argument('--hidden_sizes', type=int, nargs='+', default=[128, 64], help='Hidden layer sizes')
    
    # Checkpointing
    parser.add_argument('--checkpoint_dir', type=str, default='checkpoints', help='Checkpoint directory')
    parser.add_argument('--save_freq', type=int, default=100, help='Save checkpoint every N iterations')
    
    # Logging
    parser.add_argument('--log_freq', type=int, default=10, help='Log metrics every N iterations')
    
    return parser.parse_args()


def create_checkpoint_dir(checkpoint_dir: str):
    """Create checkpoint directory if it doesn't exist."""
    Path(checkpoint_dir).mkdir(parents=True, exist_ok=True)


def save_checkpoint(model: ActorCritic, iteration: int, checkpoint_dir: str):
    """Save model checkpoint."""
    checkpoint_path = os.path.join(checkpoint_dir, f'checkpoint_{iteration}.eqx')
    
    # Use equinox.tree_serialise_leaves for proper serialization
    # Save only the model parameters (arrays), not the structure
    # This saves directly to file
    eqx.tree_serialise_leaves(checkpoint_path, model)
    
    # Also save metadata separately
    metadata_path = os.path.join(checkpoint_dir, f'checkpoint_{iteration}_metadata.pkl')
    with open(metadata_path, 'wb') as f:
        pickle.dump({
            'iteration': iteration,
        }, f)
    
    print(f"Saved checkpoint to {checkpoint_path} and metadata to {metadata_path}")


def main():
    """Main training function."""
    args = parse_args()
    
    # Create checkpoint directory
    create_checkpoint_dir(args.checkpoint_dir)
    
    # Initialize environment
    print("Initializing environment...")
    key = jax.random.PRNGKey(42)
    
    # Create single environment to get params and init_state
    env_params, init_state = RobotaxiEnv.init_params(
        key=key,
        map_id=args.map_id,
        max_steps=args.max_steps,
        path_length=100,
        fps=60,
        perception_radius=5.0,
        num_ray_sensors=32,
    )
    
    # Create N copies of init_state for parallel environments
    init_states = [init_state] * args.n_envs
    
    # Create vectorized environment
    vec_env = VectorizedEnv(
        env_class=RobotaxiEnv,
        env_params=env_params,
        init_states=init_states,
        n_envs=args.n_envs,
    )
    
    # Get observation dimension by getting one observation
    test_obs, _ = RobotaxiEnv.reset(key, env_params, init_state)
    obs_dim = test_obs.as_vector().shape[0] if hasattr(test_obs, 'as_vector') else test_obs.shape[0]
    print(f"Observation dimension: {obs_dim}")
    
    # Initialize model
    print("Initializing Actor-Critic model...")
    key, model_key = jax.random.split(key)
    model = ActorCritic(
        obs_dim=int(obs_dim),  # RobotaxiEnv observation dimension (dynamic)
        action_dim=2,
        hidden_sizes=tuple(args.hidden_sizes),
        actor_lr=args.actor_lr,
        critic_lr=args.critic_lr,
        key=model_key,
    )
    
    # Create optimizers
    actor_optimizer = optax.adam(learning_rate=args.actor_lr)
    critic_optimizer = optax.adam(learning_rate=args.critic_lr)
    
    # Initialize optimizer states
    # Use partition to separate arrays from structure
    actor_diff, actor_static = eqx.partition(model.actor, eqx.is_inexact_array)
    critic_diff, critic_static = eqx.partition(model.critic, eqx.is_inexact_array)
    
    actor_opt_state = actor_optimizer.init(actor_diff)
    critic_opt_state = critic_optimizer.init(critic_diff)
    
    # Training loop
    print(f"Starting training for {args.n_iterations} iterations...")
    key, reset_key = jax.random.split(key)
    states = vec_env.reset(reset_key)[1]
    
    for iteration in range(args.n_iterations):
        key, iter_key = jax.random.split(key)
        
        # Collect rollouts
        print(f"Iteration {iteration}: Collecting rollouts...")
        buffer = ReplayBuffer(args.n_steps, args.n_envs, obs_dim=int(obs_dim), action_dim=2)
        
        # Collect trajectories
        for step in range(args.n_steps):
            # Get observations
            obs_list = []
            for state in states:
                obs_obj = RobotaxiEnv.get_observation(state, env_params)
                obs_vec = obs_obj.as_vector() if hasattr(obs_obj, 'as_vector') else obs_obj
                obs_list.append(obs_vec)
            obs = jnp.stack(obs_list)
            
            # Get actions from policy
            key, *action_keys = jax.random.split(key, args.n_envs + 1)
            actions = []
            log_probs = []
            values = []
            
            for i, action_key in enumerate(action_keys):
                action, log_prob, value = model.get_action(obs[i], action_key)
                actions.append(action)
                log_probs.append(log_prob)
                values.append(value)
            
            actions = jnp.stack(actions)
            log_probs = jnp.stack(log_probs)
            values = jnp.stack(values)
            
            # Scale actions to environment range
            scaled_actions = jnp.stack([
                jnp.array([
                    actions[i, 0] * env_params.max_acceleration,
                    actions[i, 1] * env_params.max_steering_angle,
                ]) for i in range(args.n_envs)
            ])
            
            # Step environments
            key, env_key = jax.random.split(key)
            next_obs, next_states, rewards, dones, infos = vec_env.step(
                env_key, states, scaled_actions
            )
            
            # Store in buffer
            buffer.add(obs, actions, rewards, values, log_probs, dones)
            
            # Update states
            states = next_states
        
        # Compute advantages
        print(f"Iteration {iteration}: Computing advantages...")
        obs_all, actions_all, rewards_all, values_all, old_log_probs_all, dones_all = buffer.get_all()
        
        # Get final values for bootstrapping (vectorized - faster!)
        final_obs = obs_all[-1]
        final_values = model.get_values_batch(final_obs)
        
        # Compute GAE
        advantages, returns = compute_gae(
            rewards_all, values_all, dones_all, final_values,
            gamma=args.gamma, gae_lambda=args.gae_lambda
        )
        
        # Normalize advantages
        advantages = normalize_advantages(advantages)
        
        # Flatten for batching
        obs_flat = flatten_first_two_dims(obs_all)
        actions_flat = flatten_first_two_dims(actions_all)
        old_log_probs_flat = flatten_first_two_dims(old_log_probs_all)
        advantages_flat = flatten_first_two_dims(advantages)
        returns_flat = flatten_first_two_dims(returns)
        
        n_samples = obs_flat.shape[0]
        
        # Update policy for multiple epochs
        print(f"Iteration {iteration}: Updating policy...")
        total_policy_loss = 0.0
        total_value_loss = 0.0
        total_entropy = 0.0
        
        key, shuffle_key = jax.random.split(key)
        
        for epoch in range(args.n_update_epochs):
            # Shuffle data
            key, shuffle_key = jax.random.split(key)
            indices = jax.random.permutation(shuffle_key, n_samples)
            
            obs_shuffled = obs_flat[indices]
            actions_shuffled = actions_flat[indices]
            old_log_probs_shuffled = old_log_probs_flat[indices]
            advantages_shuffled = advantages_flat[indices]
            returns_shuffled = returns_flat[indices]
            
            # Process in batches
            for i in range(0, n_samples, args.batch_size):
                batch_obs = obs_shuffled[i:i+args.batch_size]
                batch_actions = actions_shuffled[i:i+args.batch_size]
                batch_old_log_probs = old_log_probs_shuffled[i:i+args.batch_size]
                batch_advantages = advantages_shuffled[i:i+args.batch_size]
                batch_returns = returns_shuffled[i:i+args.batch_size]
                
                # Compute new log probs, values, and entropy (vectorized - much faster!)
                batch_new_log_probs = model.get_log_probs_batch(batch_obs, batch_actions)
                batch_values = model.get_values_batch(batch_obs)
                batch_entropy = model.get_entropy_batch(batch_obs)
                
                # Compute loss
                total_loss, policy_loss, value_loss = compute_ppo_loss(
                    batch_old_log_probs,
                    batch_new_log_probs,
                    batch_values,
                    batch_returns,
                    batch_advantages,
                    batch_entropy,
                    clip_epsilon=args.clip_epsilon,
                    value_coeff=args.value_coeff,
                    entropy_coeff=args.entropy_coeff,
                )
                
                # Compute gradients and update model separately for actor and critic
                # Update actor
                def actor_loss_fn(actor):
                    temp_model = eqx.tree_at(lambda m: m.actor, model, actor)
                    # Use vectorized version - compute new log_probs and entropy with new actor
                    new_log_probs = temp_model.get_log_probs_batch(batch_obs, batch_actions)
                    new_entropy = temp_model.get_entropy_batch(batch_obs)
                    loss, _, _ = compute_ppo_loss(
                        batch_old_log_probs,
                        new_log_probs,
                        batch_values,  # Use current critic values
                        batch_returns,
                        batch_advantages,
                        new_entropy,  # Use entropy from new actor
                        clip_epsilon=args.clip_epsilon,
                        value_coeff=args.value_coeff,
                        entropy_coeff=args.entropy_coeff,
                    )
                    return loss
                
                # Partition actor into arrays and structure
                actor_diff, actor_static = eqx.partition(model.actor, eqx.is_inexact_array)
                
                # Compute loss and gradients
                actor_loss, actor_grads = eqx.filter_value_and_grad(actor_loss_fn)(model.actor)
                
                # Partition grads
                actor_grads_diff, _ = eqx.partition(actor_grads, eqx.is_inexact_array)
                
                # Update optimizer
                actor_updates, actor_opt_state = actor_optimizer.update(
                    actor_grads_diff, actor_opt_state
                )
                
                # Apply updates
                actor_diff_updated = optax.apply_updates(actor_diff, actor_updates)
                actor_updated = eqx.combine(actor_diff_updated, actor_static)
                model = eqx.tree_at(lambda m: m.actor, model, actor_updated)
                
                # Update critic (use updated actor for log_probs and entropy)
                def critic_loss_fn(critic):
                    temp_model = eqx.tree_at(lambda m: m.critic, model, critic)
                    # Use vectorized version - compute new values with new critic
                    new_values = temp_model.get_values_batch(batch_obs)
                    # Use current actor (may have been updated) for log_probs and entropy
                    current_log_probs = model.get_log_probs_batch(batch_obs, batch_actions)
                    current_entropy = model.get_entropy_batch(batch_obs)
                    _, _, value_loss = compute_ppo_loss(
                        batch_old_log_probs,
                        current_log_probs,
                        new_values,
                        batch_returns,
                        batch_advantages,
                        current_entropy,
                        clip_epsilon=args.clip_epsilon,
                        value_coeff=args.value_coeff,
                        entropy_coeff=args.entropy_coeff,
                    )
                    return value_loss
                
                # Partition critic into arrays and structure
                critic_diff, critic_static = eqx.partition(model.critic, eqx.is_inexact_array)
                
                # Compute loss and gradients
                critic_loss, critic_grads = eqx.filter_value_and_grad(critic_loss_fn)(model.critic)
                
                # Partition grads
                critic_grads_diff, _ = eqx.partition(critic_grads, eqx.is_inexact_array)
                
                # Update optimizer
                critic_updates, critic_opt_state = critic_optimizer.update(
                    critic_grads_diff, critic_opt_state
                )
                
                # Apply updates
                critic_diff_updated = optax.apply_updates(critic_diff, critic_updates)
                critic_updated = eqx.combine(critic_diff_updated, critic_static)
                model = eqx.tree_at(lambda m: m.critic, model, critic_updated)
                
                total_policy_loss += float(policy_loss)
                total_value_loss += float(value_loss)
                total_entropy += float(jnp.mean(batch_entropy))
        
        # Log metrics
        n_batches = (n_samples // args.batch_size) * args.n_update_epochs
        avg_policy_loss = total_policy_loss / n_batches
        avg_value_loss = total_value_loss / n_batches
        avg_entropy = total_entropy / n_batches
        avg_reward = float(jnp.mean(rewards_all))
        
        if iteration % args.log_freq == 0:
            print(f"Iteration {iteration}:")
            print(f"  Policy Loss: {avg_policy_loss:.4f}")
            print(f"  Value Loss: {avg_value_loss:.4f}")
            print(f"  Entropy: {avg_entropy:.4f}")
            print(f"  Avg Reward: {avg_reward:.4f}")
        
        # Save checkpoint
        if (iteration + 1) % args.save_freq == 0:
            save_checkpoint(model, iteration + 1, args.checkpoint_dir)
        
        # Reset environments that are done (handle autoreset manually if needed)
        # For now, we'll let the environment handle it through AutoResetWrapper if used
    
    # Save final checkpoint
    save_checkpoint(model, args.n_iterations, args.checkpoint_dir)
    print("Training completed!")


if __name__ == '__main__':
    main()

