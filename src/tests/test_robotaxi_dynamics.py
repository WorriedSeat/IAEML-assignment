"""Unit tests for RobotaxiEnv vehicle dynamics."""
import jax
import jax.numpy as jnp
import pytest

from env.robotaxi import RobotaxiEnv, RobotaxiEnvParams


class TestVehicleDynamics:
    """Test vehicle dynamics calculations."""
    
    def test_acceleration_increases_velocity(self):
        """Test that acceleration increases velocity over time."""
        key = jax.random.PRNGKey(0)
        env_params, init_state = RobotaxiEnv.init_params(
            key=key, map_id=0, max_steps=100, path_length=50, fps=60
        )
        
        obs, state = RobotaxiEnv.reset(key, env_params, init_state)
        initial_speed = jnp.linalg.norm(state.velocity)
        assert initial_speed == 0.0, "Initial speed should be zero"
        
        # Apply forward acceleration
        action = jnp.array([1.0, 0.0])  # accelerate forward, no steering
        
        for _ in range(10):
            obs, state, _, _, _ = RobotaxiEnv.step(key, state, action, env_params)
        
        final_speed = jnp.linalg.norm(state.velocity)
        assert final_speed > 0.01, "Speed should increase with acceleration"
    
    def test_friction_decreases_velocity(self):
        """Test that friction decreases velocity when no acceleration is applied."""
        key = jax.random.PRNGKey(0)
        env_params, init_state = RobotaxiEnv.init_params(
            key=key, map_id=0, max_steps=100, path_length=50, fps=60
        )
        
        obs, state = RobotaxiEnv.reset(key, env_params, init_state)
        
        # Accelerate to get some speed
        action = jnp.array([1.0, 0.0])
        for _ in range(5):
            obs, state, _, _, _ = RobotaxiEnv.step(key, state, action, env_params)
        
        speed_after_accel = jnp.linalg.norm(state.velocity)
        assert speed_after_accel > 0.01, "Should have speed after acceleration"
        
        # Stop accelerating and let friction act
        action = jnp.array([0.0, 0.0])
        for _ in range(20):
            obs, state, _, _, _ = RobotaxiEnv.step(key, state, action, env_params)
        
        speed_after_friction = jnp.linalg.norm(state.velocity)
        assert speed_after_friction < speed_after_accel, "Friction should reduce speed"
    
    def test_steering_changes_direction(self):
        """Test that steering changes the agent's forward direction."""
        key = jax.random.PRNGKey(0)
        env_params, init_state = RobotaxiEnv.init_params(
            key=key, map_id=0, max_steps=100, path_length=50, fps=60
        )
        
        obs, state = RobotaxiEnv.reset(key, env_params, init_state)
        initial_dir = state.agent_forward_dir.copy()
        
        # Apply steering (with some acceleration to allow turning)
        action = jnp.array([0.5, 0.3])  # accelerate + steer right
        
        for _ in range(30):
            obs, state, _, _, _ = RobotaxiEnv.step(key, state, action, env_params)
        
        final_dir = state.agent_forward_dir
        
        # Check that direction changed
        dot_product = jnp.dot(initial_dir, final_dir)
        angle_diff = jnp.arccos(jnp.clip(dot_product, -1.0, 1.0))
        assert angle_diff > 0.01, "Direction should change with steering"
    
    def test_angular_velocity_with_steering(self):
        """Test that steering affects angular velocity."""
        key = jax.random.PRNGKey(0)
        env_params, init_state = RobotaxiEnv.init_params(
            key=key, map_id=0, max_steps=100, path_length=50, fps=60
        )
        
        obs, state = RobotaxiEnv.reset(key, env_params, init_state)
        assert state.angular_velocity == 0.0, "Initial angular velocity should be zero"
        
        # Apply steering
        action = jnp.array([0.0, 0.5])  # no acceleration, maximum steering
        
        obs, state, _, _, _ = RobotaxiEnv.step(key, state, action, env_params)
        
        assert jnp.abs(state.angular_velocity) > 0.001, "Angular velocity should change with steering"
    
    def test_position_updates_with_velocity(self):
        """Test that position updates based on velocity."""
        key = jax.random.PRNGKey(0)
        env_params, init_state = RobotaxiEnv.init_params(
            key=key, map_id=0, max_steps=100, path_length=50, fps=60
        )
        
        obs, state = RobotaxiEnv.reset(key, env_params, init_state)
        initial_pos = state.agent_pos.copy()
        
        # Accelerate forward
        action = jnp.array([1.0, 0.0])
        
        for _ in range(10):
            obs, state, _, _, _ = RobotaxiEnv.step(key, state, action, env_params)
        
        final_pos = state.agent_pos
        displacement = jnp.linalg.norm(final_pos - initial_pos)
        assert displacement > 0.001, "Position should change with velocity"
    
    def test_max_acceleration_limit(self):
        """Test that acceleration is clamped to max_acceleration."""
        key = jax.random.PRNGKey(0)
        env_params, init_state = RobotaxiEnv.init_params(
            key=key, map_id=0, max_steps=100, path_length=50, fps=60,
            max_acceleration=2.0
        )
        
        obs, state = RobotaxiEnv.reset(key, env_params, init_state)
        
        # Try to apply excessive acceleration
        excessive_action = jnp.array([10.0, 0.0])  # Much larger than max
        
        obs, state, _, _, _ = RobotaxiEnv.step(key, state, excessive_action, env_params)
        
        # Check that velocity increase is bounded by max_acceleration
        speed = jnp.linalg.norm(state.velocity)
        max_possible_speed = env_params.max_acceleration * env_params.step_size * 2  # 2 steps worth
        assert speed <= max_possible_speed * 1.5, "Speed should be bounded by max_acceleration"
    
    def test_max_steering_limit(self):
        """Test that steering is clamped to max_steering_angle."""
        key = jax.random.PRNGKey(0)
        env_params, init_state = RobotaxiEnv.init_params(
            key=key, map_id=0, max_steps=100, path_length=50, fps=60,
            max_steering_angle=0.5
        )
        
        obs, state = RobotaxiEnv.reset(key, env_params, init_state)
        initial_dir = state.agent_forward_dir.copy()
        
        # Try to apply excessive steering
        excessive_action = jnp.array([0.0, 10.0])  # Much larger than max
        
        for _ in range(10):
            obs, state, _, _, _ = RobotaxiEnv.step(key, state, excessive_action, env_params)
        
        # Angular velocity should be bounded
        assert jnp.abs(state.angular_velocity) <= env_params.max_angular_velocity * 1.1, \
            "Angular velocity should be bounded by max_angular_velocity"


if __name__ == "__main__":
    pytest.main([__file__])

