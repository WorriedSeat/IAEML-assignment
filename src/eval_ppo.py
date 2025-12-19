"""
Evaluation script for trained PPO agent.

This script loads a trained model and evaluates it on the RobotaxiEnv,
recording videos and computing metrics.
"""
import jax
import jax.numpy as jnp
import argparse
import os
import pickle
import math
from functools import partial
from pathlib import Path
from typing import Tuple, List

import sys
sys.path.insert(0, os.path.join(os.path.dirname(__file__)))

import equinox as eqx

# For video saving
try:
    import imageio
    HAS_IMAGEIO = True
except ImportError:
    HAS_IMAGEIO = False
    print("Warning: imageio not installed. Video saving will be disabled.")
    print("Install with: pip install imageio")

from env.robotaxi import RobotaxiEnv
from algorithms.actor_critic import ActorCritic
from utils.renderer import PygameFrontend
from utils.autoreset import AutoResetWrapper


def parse_args():
    """Parse command line arguments."""
    parser = argparse.ArgumentParser(description='Evaluate trained PPO agent')
    
    parser.add_argument('--checkpoint', type=str, required=True, help='Path to checkpoint file')
    parser.add_argument('--map_id', type=int, default=1, help='Map ID (0, 1, or 2)')
    parser.add_argument('--n_episodes', type=int, default=10, help='Number of episodes to evaluate')
    parser.add_argument('--max_steps', type=int, default=10000, help='Max steps per episode')
    parser.add_argument('--render', action='store_true', help='Render episodes visually')
    parser.add_argument('--save_video', action='store_true', help='Save video of episodes')
    parser.add_argument('--video_dir', type=str, default='videos', help='Directory to save videos')
    
    return parser.parse_args()


def load_checkpoint(checkpoint_path: str, model_template: ActorCritic) -> Tuple[ActorCritic, int]:
    """
    Load model from checkpoint.
    
    Args:
        checkpoint_path: Path to checkpoint file (.eqx)
        model_template: Template model with same structure to load into
        
    Returns:
        Tuple of (loaded model, iteration)
    """
    import equinox as eqx
    
    # Load model using Equinox deserialization
    model = eqx.tree_deserialise_leaves(checkpoint_path, model_template)
    
    # Try to load metadata
    metadata_path = checkpoint_path.replace('.eqx', '_metadata.pkl')
    iteration = 0
    if os.path.exists(metadata_path):
        with open(metadata_path, 'rb') as f:
            metadata = pickle.load(f)
            iteration = metadata.get('iteration', 0)
    
    print(f"Loaded checkpoint from iteration {iteration}")
    return model, iteration


def evaluate_episode(
    model: ActorCritic,
    env_params,
    init_state,
    max_steps: int,
    render: bool = False,
) -> dict:
    """
    Evaluate agent for one episode.
    
    Args:
        model: ActorCritic model
        env_params: Environment parameters
        init_state: Initial state
        max_steps: Maximum steps per episode
        render: Whether to render
        
    Returns:
        Dictionary with episode metrics
    """
    key = jax.random.PRNGKey(0)
    
    # Reset environment
    obs, state = RobotaxiEnv.reset(key, env_params, init_state)
    obs_vec = obs.as_vector() if hasattr(obs, 'as_vector') else obs
    
    total_reward = 0.0
    steps = 0
    done = False
    reached_goal = False
    
    # Scale actions
    max_acceleration = env_params.max_acceleration
    max_steering_angle = env_params.max_steering_angle
    
    while not done and steps < max_steps:
        # Get action from policy (deterministic: use mean, not sample)
        # For evaluation, we can use the mean action directly
        mean_action = model.actor(obs_vec)
        scaled_action = jnp.array([
            mean_action[0] * max_acceleration,
            mean_action[1] * max_steering_angle,
        ])
        
        # Step environment
        key, step_key = jax.random.split(key)
        next_obs, next_state, reward, done, info = RobotaxiEnv.step(
            step_key, state, scaled_action, env_params
        )
        
        total_reward += float(reward)
        steps += 1
        
        # Check if goal reached
        if done and 'goal_reached' in info:
            reached_goal = info['goal_reached']
        elif done:
            # Check if goal was reached by checking distance
            distance_to_goal = jnp.linalg.norm(state.agent_pos - state.goal_pos)
            reached_goal = distance_to_goal < 1.0
        
        # Update for next iteration
        state = next_state
        obs_vec = next_obs.as_vector() if hasattr(next_obs, 'as_vector') else next_obs
    
    return {
        'total_reward': total_reward,
        'steps': steps,
        'reached_goal': bool(reached_goal),
        'done': bool(done),
    }


def main():
    """Main evaluation function."""
    args = parse_args()
    
    # Initialize environment to get parameters
    key = jax.random.PRNGKey(42)
    env_params, init_state = RobotaxiEnv.init_params(
        key=key,
        map_id=args.map_id,
        max_steps=args.max_steps,
        path_length=100,
        fps=60,
        perception_radius=5.0,
        num_ray_sensors=32,
    )
    
    # Get observation dimension
    test_obs, _ = RobotaxiEnv.reset(key, env_params, init_state)
    obs_dim = test_obs.as_vector().shape[0] if hasattr(test_obs, 'as_vector') else test_obs.shape[0]
    
    # Create template model for deserialization
    from algorithms.actor_critic import ActorCritic
    key, model_key = jax.random.split(key)
    model_template = ActorCritic(
        obs_dim=int(obs_dim),
        action_dim=2,
        hidden_sizes=(128, 64),
        actor_lr=3e-4,
        critic_lr=3e-4,
        key=model_key,
    )
    
    # Load model
    print(f"Loading model from {args.checkpoint}...")
    model, loaded_iteration = load_checkpoint(args.checkpoint, model_template)
    
    # Environment already initialized above
    
    # Evaluation metrics
    all_rewards = []
    all_steps = []
    success_count = 0
    
    print(f"Evaluating agent for {args.n_episodes} episodes...")
    
    if args.render:
        # Use renderer for visual evaluation (without AutoResetWrapper for better control)
        print("Starting visual evaluation...")
        print("Press ESC or close window to exit.")
        print("Episodes will automatically reset when they end (collision, goal, or timeout).")
        
        from utils.renderer import PygameFrontend
        import pygame
        import time
        
        # Create agent function for renderer
        def agent_fn(state):
            obs = RobotaxiEnv.get_observation(state, env_params)
            obs_vec = obs.as_vector() if hasattr(obs, 'as_vector') else obs
            
            # Get mean action (deterministic)
            mean_action = model.actor(obs_vec)
            scaled_action = jnp.array([
                mean_action[0] * env_params.max_acceleration,
                mean_action[1] * env_params.max_steering_angle,
            ])
            return scaled_action
        
        # Initialize pygame and renderer manually for better control
        pygame.init()
        h, w = int(env_params.map_height_width[0]), int(env_params.map_height_width[1])
        CELL_SIZE = 40
        screen = pygame.display.set_mode((w * CELL_SIZE, h * CELL_SIZE))
        pygame.display.set_caption("PPO Agent Evaluation")
        clock = pygame.time.Clock()
        FPS = 60
        
        key = jax.random.PRNGKey(0)
        obs, state = RobotaxiEnv.reset(key, env_params, init_state)
        
        running = True
        episode_count = 0
        episode_steps = 0
        last_done_time = 0
        
        # Video recording setup
        video_dir = Path(args.video_dir)
        if args.save_video:
            if not HAS_IMAGEIO:
                print("Warning: imageio not installed. Cannot save videos.")
                print("Install with: pip install imageio")
                args.save_video = False
            else:
                video_dir.mkdir(parents=True, exist_ok=True)
                print(f"Videos will be saved to: {video_dir}")
        
        frames_buffer: List = []  # Store frames for current episode
        
        # Use renderer utilities for drawing
        from utils import utils as render_utils
        rotate_to_map_f = partial(
            render_utils.convert_to_map_view, map_shape=env_params.map_height_width
        )
        rotate_to_map_vmap = jax.vmap(rotate_to_map_f, in_axes=(0))
        
        # Colors (from renderer)
        WHITE = (255, 255, 255)
        BLACK = (0, 0, 0)
        DARK_GRAY = (30, 30, 30)
        RED = (200, 50, 50)
        BLUE = (50, 50, 200)
        GREEN = (50, 200, 50)
        YELLOW = (200, 200, 50)
        
        while running:
            for event in pygame.event.get():
                if event.type == pygame.QUIT:
                    running = False
                if event.type == pygame.KEYDOWN:
                    if event.key == pygame.K_ESCAPE:
                        running = False
            
            # Get action from model
            obs_vec = obs.as_vector() if hasattr(obs, 'as_vector') else obs
            mean_action = model.actor(obs_vec)
            scaled_action = jnp.array([
                mean_action[0] * env_params.max_acceleration,
                mean_action[1] * env_params.max_steering_angle,
            ])
            
            # Step environment
            key, step_key = jax.random.split(key)
            next_obs, next_state, reward, done, info = RobotaxiEnv.step(
                step_key, state, scaled_action, env_params
            )
            
            episode_steps += 1
            
            # Draw frame
            screen.fill(WHITE)
            
            # Convert to map coordinates
            path_array = rotate_to_map_vmap(state.path_array)
            static_obst_map = rotate_to_map_vmap(state.static_obstacles)
            kin_obst_map = rotate_to_map_vmap(state.kinematic_obstacles)
            agent_pos = rotate_to_map_vmap(jnp.atleast_2d(state.agent_pos))[0]
            goal_pos = rotate_to_map_vmap(jnp.atleast_2d(state.goal_pos))[0]
            
            # Draw path
            for i in range(len(path_array) - 1):
                y1, x1 = path_array[i]
                y2, x2 = path_array[i + 1]
                start = (int((x1 + 0.5) * CELL_SIZE), int((y1 + 0.5) * CELL_SIZE))
                end = (int((x2 + 0.5) * CELL_SIZE), int((y2 + 0.5) * CELL_SIZE))
                pygame.draw.line(screen, BLUE, start, end, 3)
            
            # Draw obstacles
            for pos in kin_obst_map:
                y, x = pos
                center = (int((x + 0.5) * CELL_SIZE), int((y + 0.5) * CELL_SIZE))
                pygame.draw.circle(screen, RED, center, CELL_SIZE // 2)
            for pos in static_obst_map:
                y, x = pos
                center = (int((x + 0.5) * CELL_SIZE), int((y + 0.5) * CELL_SIZE))
                pygame.draw.circle(screen, DARK_GRAY, center, CELL_SIZE // 2)
            
            # Draw goal
            y, x = goal_pos
            goal_center = (int((x + 0.5) * CELL_SIZE), int((y + 0.5) * CELL_SIZE))
            pygame.draw.circle(screen, GREEN, goal_center, CELL_SIZE // 2)
            
            # Draw agent
            y, x = agent_pos
            agent_center = (int((x + 0.5) * CELL_SIZE), int((y + 0.5) * CELL_SIZE))
            pygame.draw.circle(screen, BLUE, agent_center, CELL_SIZE // 2)
            
            # Draw direction
            agent_forward_dir = jnp.flip(state.agent_forward_dir) * jnp.array([-1, 1])
            norm = math.sqrt(agent_forward_dir[0]**2 + agent_forward_dir[1]**2) + 1e-6
            dir_vec_px = (
                int(agent_forward_dir[1] / norm * (CELL_SIZE // 2)),
                int(agent_forward_dir[0] / norm * (CELL_SIZE // 2)),
            )
            end_pos = (agent_center[0] + dir_vec_px[0], agent_center[1] + dir_vec_px[1])
            pygame.draw.line(screen, YELLOW, agent_center, end_pos, 3)
            
            # Draw velocity if available
            if hasattr(state, 'velocity'):
                velocity = state.velocity
                vel_magnitude = math.sqrt(float(velocity[0]**2 + velocity[1]**2))
                if vel_magnitude > 0.01:
                    vel_display = jnp.flip(velocity) * jnp.array([-1, 1])
                    vel_norm = math.sqrt(vel_display[0]**2 + vel_display[1]**2) + 1e-6
                    vel_px = (
                        int(vel_display[1] / vel_norm * vel_magnitude * CELL_SIZE * 0.5),
                        int(vel_display[0] / vel_norm * vel_magnitude * CELL_SIZE * 0.5),
                    )
                    vel_end = (agent_center[0] + vel_px[0], agent_center[1] + vel_px[1])
                    pygame.draw.line(screen, (255, 100, 100), agent_center, vel_end, 2)
            
            # Draw episode info
            font = pygame.font.Font(None, 24)
            info_text = font.render(f"Episode: {episode_count+1} | Steps: {episode_steps}", True, BLACK)
            screen.blit(info_text, (10, 10))
            
            pygame.display.flip()
            clock.tick(FPS)
            
            # Save frame if recording video
            if args.save_video and HAS_IMAGEIO:
                try:
                    # Convert pygame surface to numpy array
                    frame = pygame.surfarray.array3d(screen)
                    # Transpose from (width, height, channels) to (height, width, channels)
                    frame = frame.transpose(1, 0, 2)
                    # Ensure frame is uint8 (required by imageio)
                    frame = frame.astype('uint8')
                    frames_buffer.append(frame)
                except Exception as e:
                    print(f"Warning: Failed to capture frame: {e}")
            
            # Handle episode end
            if done:
                episode_count += 1
                distance_to_goal = float(jnp.linalg.norm(next_state.agent_pos - next_state.goal_pos))
                time_steps = int(next_state.time)
                
                # Check why episode ended
                goal_reached = distance_to_goal < 1.0
                reason = "Goal reached!" if goal_reached else ("Timeout" if time_steps >= env_params.max_steps_in_episode else "Collision")
                
                print(f"\nEpisode {episode_count} ended - {reason}:")
                print(f"  Steps: {episode_steps}")
                print(f"  Distance to goal: {distance_to_goal:.2f}")
                print(f"  Time: {time_steps}/{env_params.max_steps_in_episode}")
                print(f"  Final reward: {float(reward):.2f}")
                
                # Save video if recording
                if args.save_video and HAS_IMAGEIO and len(frames_buffer) > 0:
                    # Use GIF format which works without ffmpeg
                    video_filename = video_dir / f"episode_{episode_count}_iter_{loaded_iteration}.gif"
                    print(f"  Saving video to {video_filename}...")
                    try:
                        # Save frames as GIF (works without ffmpeg backend)
                        # Limit FPS to 30 for GIF to keep file size reasonable
                        # Note: GIF supports up to 30 FPS effectively
                        imageio.mimsave(
                            str(video_filename),
                            frames_buffer,
                            fps=30,  # GIF works better with lower FPS
                            loop=0,  # Loop infinitely
                        )
                        print(f"  Video saved successfully as GIF!")
                    except Exception as e:
                        print(f"  Error saving video: {e}")
                        import traceback
                        traceback.print_exc()
                    frames_buffer = []  # Clear buffer
                
                # Wait a bit before reset (1 second)
                time.sleep(1.0)
                
                # Reset for next episode
                key, reset_key = jax.random.split(key)
                obs, state = RobotaxiEnv.reset(reset_key, env_params, init_state)
                episode_steps = 0
            else:
                obs, state = next_obs, next_state
        
        pygame.quit()
        print(f"\nTotal episodes shown: {episode_count}")
    else:
        # Non-visual evaluation
        for episode in range(args.n_episodes):
            key, episode_key = jax.random.split(key)
            
            metrics = evaluate_episode(
                model, env_params, init_state, args.max_steps, render=False
            )
            
            all_rewards.append(metrics['total_reward'])
            all_steps.append(metrics['steps'])
            if metrics['reached_goal']:
                success_count += 1
            
            if (episode + 1) % 10 == 0:
                print(f"Episode {episode + 1}/{args.n_episodes}")
                print(f"  Reward: {metrics['total_reward']:.2f}")
                print(f"  Steps: {metrics['steps']}")
                print(f"  Goal reached: {metrics['reached_goal']}")
    
    # Print summary statistics
    print("\n" + "="*60)
    print("Evaluation Summary")
    print("="*60)
    if len(all_rewards) > 0:
        print(f"Episodes: {len(all_rewards)}")
        print(f"Success Rate: {success_count / len(all_rewards) * 100:.2f}%")
        print(f"Average Reward: {sum(all_rewards) / len(all_rewards):.2f}")
        print(f"Average Steps: {sum(all_steps) / len(all_steps):.2f}")
        print(f"Min Reward: {min(all_rewards):.2f}")
        print(f"Max Reward: {max(all_rewards):.2f}")
    else:
        print("No episodes evaluated (render mode)")
    print("="*60)


if __name__ == '__main__':
    main()


