"""Manual test script for RobotaxiEnv to verify dynamics without GUI."""
import jax
import jax.numpy as jnp

from env.robotaxi import RobotaxiEnv


def test_dynamics():
    """Test that vehicle dynamics work correctly."""
    print("Testing RobotaxiEnv dynamics...")
    
    key = jax.random.PRNGKey(0)
    env_params, init_state = RobotaxiEnv.init_params(
        key=key,
        map_id=0,
        max_steps=100,
        path_length=50,
        fps=60,
    )
    
    print(f"[OK] Environment initialized")
    print(f"  Max acceleration: {env_params.max_acceleration}")
    print(f"  Max steering angle: {env_params.max_steering_angle}")
    print(f"  Friction coefficient: {env_params.friction_coefficient}")
    
    # Test reset
    obs, state = RobotaxiEnv.reset(key, env_params, init_state)
    print(f"[OK] Reset successful")
    print(f"  Initial velocity: {state.velocity}")
    print(f"  Initial angular velocity: {state.angular_velocity}")
    print(f"  Initial speed: {jnp.linalg.norm(state.velocity)}")
    
    # Test step with acceleration only
    print("\nTesting forward acceleration...")
    action = jnp.array([1.0, 0.0])  # accelerate forward, no steering
    for i in range(10):
        obs, state, reward, done, info = RobotaxiEnv.step(key, state, action, env_params)
        speed = jnp.linalg.norm(state.velocity)
        print(f"  Step {i+1}: speed={speed:.3f}, reward={reward:.3f}, done={done}")
    
    assert speed > 0.01, "Vehicle should be moving after acceleration"
    print("[OK] Acceleration works correctly")
    
    # Test step with steering only
    print("\nTesting steering...")
    obs, state = RobotaxiEnv.reset(key, env_params, init_state)
    action = jnp.array([0.5, 0.3])  # accelerate + steer right
    initial_dir = state.agent_forward_dir.copy()
    for i in range(20):
        obs, state, reward, done, info = RobotaxiEnv.step(key, state, action, env_params)
    final_dir = state.agent_forward_dir
    angle_diff = jnp.arctan2(
        initial_dir[1] * final_dir[0] - initial_dir[0] * final_dir[1],
        initial_dir[0] * final_dir[0] + initial_dir[1] * final_dir[1]
    )
    print(f"  Direction changed by {angle_diff:.3f} radians")
    assert jnp.abs(angle_diff) > 0.01, "Direction should change with steering"
    print("[OK] Steering works correctly")
    
    # Test friction
    print("\nTesting friction...")
    obs, state = RobotaxiEnv.reset(key, env_params, init_state)
    action = jnp.array([1.0, 0.0])
    # Accelerate for a bit
    for i in range(10):
        obs, state, reward, done, info = RobotaxiEnv.step(key, state, action, env_params)
    speed_with_accel = jnp.linalg.norm(state.velocity)
    print(f"  Speed with acceleration: {speed_with_accel:.3f}")
    
    # Stop accelerating and let friction act
    action = jnp.array([0.0, 0.0])
    for i in range(20):
        obs, state, reward, done, info = RobotaxiEnv.step(key, state, action, env_params)
        speed = jnp.linalg.norm(state.velocity)
    print(f"  Speed after friction: {speed:.3f}")
    assert speed < speed_with_accel, "Friction should reduce speed"
    print("[OK] Friction works correctly")
    
    # Test observation
    print("\nTesting observation...")
    obs = RobotaxiEnv.get_observation(state, env_params)
    print(f"  Observation has velocity: {obs.velocity}")
    print(f"  Observation has speed: {obs.speed}")
    print(f"  Observation has angular_velocity: {obs.angular_velocity}")
    assert obs.velocity.shape == (2,), "Velocity should be 2D vector"
    assert obs.speed.shape == (), "Speed should be scalar"
    assert obs.angular_velocity.shape == (), "Angular velocity should be scalar"
    print("[OK] Observation structure is correct")
    
    # Test reward components
    print("\nTesting reward function...")
    obs, state = RobotaxiEnv.reset(key, env_params, init_state)
    old_distance = jnp.linalg.norm(state.agent_pos - state.goal_pos)
    action = jnp.array([0.5, 0.0])
    obs, state, reward, done, info = RobotaxiEnv.step(key, state, action, env_params)
    print(f"  Reward: {reward:.3f}")
    print(f"  Info keys: {list(info.keys())}")
    assert "speed" in info, "Info should contain speed"
    assert "angular_velocity" in info, "Info should contain angular_velocity"
    print("[OK] Reward function works correctly")
    
    print("\n[SUCCESS] All tests passed!")


if __name__ == "__main__":
    test_dynamics()

