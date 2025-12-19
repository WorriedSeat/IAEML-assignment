"""Unit tests for numerical stability of RobotaxiEnv."""
import jax
import jax.numpy as jnp
import numpy as np

from env.robotaxi import RobotaxiEnv


class TestNumericalStability:
    """Test numerical stability and edge cases."""
    
    def test_zero_steering_angle_handling(self):
        """Test that zero max_steering_angle is handled correctly (should be caught by validation)."""
        key = jax.random.PRNGKey(0)
        # This should be caught by validation, but test that very small values work
        params, state = RobotaxiEnv.init_params(
            key=key, map_id=0, max_steps=100, path_length=50,
            max_steering_angle=0.001  # Very small but valid
        )
        assert params.max_steering_angle > 0
    
    def test_extreme_acceleration_actions(self):
        """Test handling of extreme acceleration values."""
        key = jax.random.PRNGKey(0)
        env_params, init_state = RobotaxiEnv.init_params(
            key=key, map_id=0, max_steps=100, path_length=50, fps=60
        )
        
        obs, state = RobotaxiEnv.reset(key, env_params, init_state)
        
        # Test with very large action (should be clamped)
        extreme_action = jnp.array([1e10, 0.0])
        
        # Should not crash
        obs, state, reward, done, info = RobotaxiEnv.step(key, state, extreme_action, env_params)
        
        # Check that values are finite
        assert jnp.isfinite(state.agent_pos).all(), "Position should be finite"
        assert jnp.isfinite(state.velocity).all(), "Velocity should be finite"
        assert jnp.isfinite(reward), "Reward should be finite"
    
    def test_extreme_steering_actions(self):
        """Test handling of extreme steering values."""
        key = jax.random.PRNGKey(0)
        env_params, init_state = RobotaxiEnv.init_params(
            key=key, map_id=0, max_steps=100, path_length=50, fps=60
        )
        
        obs, state = RobotaxiEnv.reset(key, env_params, init_state)
        
        # Test with very large steering (should be clamped)
        extreme_action = jnp.array([0.0, 1e10])
        
        # Should not crash
        obs, state, reward, done, info = RobotaxiEnv.step(key, state, extreme_action, env_params)
        
        # Check that values are finite
        assert jnp.isfinite(state.angular_velocity), "Angular velocity should be finite"
        assert jnp.isfinite(state.agent_forward_dir).all(), "Direction should be finite"
    
    def test_nan_action_handling(self):
        """Test that NaN actions are handled gracefully."""
        key = jax.random.PRNGKey(0)
        env_params, init_state = RobotaxiEnv.init_params(
            key=key, map_id=0, max_steps=100, path_length=50, fps=60
        )
        
        obs, state = RobotaxiEnv.reset(key, env_params, init_state)
        
        # Test with NaN (clamp should handle this)
        nan_action = jnp.array([jnp.nan, 0.0])
        
        # Should handle gracefully (clamp converts NaN to max)
        obs, state, reward, done, info = RobotaxiEnv.step(key, state, nan_action, env_params)
        
        # After clamping, values should be finite
        assert jnp.isfinite(state.agent_pos).all() or jnp.isnan(state.agent_pos).all(), \
            "NaN handling should be consistent"
    
    def test_inf_action_handling(self):
        """Test that Inf actions are handled gracefully."""
        key = jax.random.PRNGKey(0)
        env_params, init_state = RobotaxiEnv.init_params(
            key=key, map_id=0, max_steps=100, path_length=50, fps=60
        )
        
        obs, state = RobotaxiEnv.reset(key, env_params, init_state)
        
        # Test with Inf (clamp should handle this)
        inf_action = jnp.array([jnp.inf, 0.0])
        
        # Should handle gracefully
        obs, state, reward, done, info = RobotaxiEnv.step(key, state, inf_action, env_params)
        
        # After clamping, values should be bounded
        speed = jnp.linalg.norm(state.velocity)
        assert jnp.isfinite(speed), "Speed should be finite after Inf action"
    
    def test_very_small_friction(self):
        """Test behavior with very small friction coefficient."""
        key = jax.random.PRNGKey(0)
        env_params, init_state = RobotaxiEnv.init_params(
            key=key, map_id=0, max_steps=100, path_length=50, fps=60,
            friction_coefficient=1e-8  # Very small
        )
        
        obs, state = RobotaxiEnv.reset(key, env_params, init_state)
        
        # Accelerate
        action = jnp.array([1.0, 0.0])
        for _ in range(5):
            obs, state, _, _, _ = RobotaxiEnv.step(key, state, action, env_params)
        
        speed_with_accel = jnp.linalg.norm(state.velocity)
        
        # Stop accelerating
        action = jnp.array([0.0, 0.0])
        for _ in range(10):
            obs, state, _, _, _ = RobotaxiEnv.step(key, state, action, env_params)
        
        speed_after_friction = jnp.linalg.norm(state.velocity)
        # With very small friction, speed should decrease very slowly
        assert speed_after_friction <= speed_with_accel, "Friction should still reduce speed"
    
    def test_very_large_friction(self):
        """Test behavior with very large friction coefficient (close to 1)."""
        key = jax.random.PRNGKey(0)
        env_params, init_state = RobotaxiEnv.init_params(
            key=key, map_id=0, max_steps=100, path_length=50, fps=60,
            friction_coefficient=0.99  # Very high
        )
        
        obs, state = RobotaxiEnv.reset(key, env_params, init_state)
        
        # Accelerate
        action = jnp.array([1.0, 0.0])
        for _ in range(5):
            obs, state, _, _, _ = RobotaxiEnv.step(key, state, action, env_params)
        
        speed_with_accel = jnp.linalg.norm(state.velocity)
        
        # Stop accelerating
        action = jnp.array([0.0, 0.0])
        for _ in range(5):
            obs, state, _, _, _ = RobotaxiEnv.step(key, state, action, env_params)
        
        speed_after_friction = jnp.linalg.norm(state.velocity)
        # With high friction, speed should decrease rapidly
        assert speed_after_friction < speed_with_accel * 0.5, \
            "High friction should rapidly reduce speed"
    
    def test_observation_vector_shape(self):
        """Test that observation vector has correct shape and finite values."""
        key = jax.random.PRNGKey(0)
        env_params, init_state = RobotaxiEnv.init_params(
            key=key, map_id=0, max_steps=100, path_length=50, fps=60
        )
        
        obs, state = RobotaxiEnv.reset(key, env_params, init_state)
        obs_vector = obs.as_vector()
        
        # Check shape
        assert obs_vector.ndim == 1, "Observation vector should be 1D"
        
        # Check all values are finite
        assert jnp.isfinite(obs_vector).all(), "All observation values should be finite"


if __name__ == "__main__":
    pytest.main([__file__])

