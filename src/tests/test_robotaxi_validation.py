"""Unit tests for RobotaxiEnv parameter validation."""
import jax
import pytest

from env.robotaxi import RobotaxiEnv


class TestParameterValidation:
    """Test parameter validation in init_params."""
    
    def test_valid_parameters(self):
        """Test that valid parameters work correctly."""
        key = jax.random.PRNGKey(0)
        params, state = RobotaxiEnv.init_params(
            key=key, map_id=0, max_steps=100, path_length=50
        )
        assert params is not None
        assert state is not None
    
    def test_negative_max_acceleration(self):
        """Test that negative max_acceleration raises ValueError."""
        key = jax.random.PRNGKey(0)
        with pytest.raises(ValueError, match="max_acceleration must be positive"):
            RobotaxiEnv.init_params(
                key=key, map_id=0, max_steps=100, path_length=50,
                max_acceleration=-1.0
            )
    
    def test_zero_max_acceleration(self):
        """Test that zero max_acceleration raises ValueError."""
        key = jax.random.PRNGKey(0)
        with pytest.raises(ValueError, match="max_acceleration must be positive"):
            RobotaxiEnv.init_params(
                key=key, map_id=0, max_steps=100, path_length=50,
                max_acceleration=0.0
            )
    
    def test_negative_max_steering_angle(self):
        """Test that negative max_steering_angle raises ValueError."""
        key = jax.random.PRNGKey(0)
        with pytest.raises(ValueError, match="max_steering_angle must be in"):
            RobotaxiEnv.init_params(
                key=key, map_id=0, max_steps=100, path_length=50,
                max_steering_angle=-0.1
            )
    
    def test_too_large_steering_angle(self):
        """Test that steering angle > π raises ValueError."""
        key = jax.random.PRNGKey(0)
        import jax.numpy as jnp
        with pytest.raises(ValueError, match="max_steering_angle must be in"):
            RobotaxiEnv.init_params(
                key=key, map_id=0, max_steps=100, path_length=50,
                max_steering_angle=jnp.pi + 0.1
            )
    
    def test_negative_friction_coefficient(self):
        """Test that negative friction_coefficient raises ValueError."""
        key = jax.random.PRNGKey(0)
        with pytest.raises(ValueError, match="friction_coefficient must be in"):
            RobotaxiEnv.init_params(
                key=key, map_id=0, max_steps=100, path_length=50,
                friction_coefficient=-0.1
            )
    
    def test_friction_coefficient_above_one(self):
        """Test that friction_coefficient > 1 raises ValueError."""
        key = jax.random.PRNGKey(0)
        with pytest.raises(ValueError, match="friction_coefficient must be in"):
            RobotaxiEnv.init_params(
                key=key, map_id=0, max_steps=100, path_length=50,
                friction_coefficient=1.5
            )
    
    def test_angular_damping_out_of_range(self):
        """Test that angular_damping outside [0, 1] raises ValueError."""
        key = jax.random.PRNGKey(0)
        with pytest.raises(ValueError, match="angular_damping must be in"):
            RobotaxiEnv.init_params(
                key=key, map_id=0, max_steps=100, path_length=50,
                angular_damping=1.5
            )
    
    def test_negative_fps(self):
        """Test that negative fps raises ValueError."""
        key = jax.random.PRNGKey(0)
        with pytest.raises(ValueError, match="fps must be positive"):
            RobotaxiEnv.init_params(
                key=key, map_id=0, max_steps=100, path_length=50,
                fps=-60
            )
    
    def test_zero_perception_radius(self):
        """Test that zero perception_radius raises ValueError."""
        key = jax.random.PRNGKey(0)
        with pytest.raises(ValueError, match="perception_radius must be positive"):
            RobotaxiEnv.init_params(
                key=key, map_id=0, max_steps=100, path_length=50,
                perception_radius=0.0
            )


if __name__ == "__main__":
    pytest.main([__file__])

