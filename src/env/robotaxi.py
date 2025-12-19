import jax
from jax import numpy as jnp
import equinox
import chex

from functools import partial
from typing import Tuple, Dict, Any

from env.base import BaseEnv, BaseEnvParams, BaseEnvState, BaseEnvObservation
from env.tasks import BaseTaskSampler
from utils import utils

# Default parameters for vehicle dynamics
DEFAULT_MAX_ACCELERATION = 2.0  # units/s^2
DEFAULT_MAX_STEERING_ANGLE = 0.5  # radians (~28.6 degrees)
DEFAULT_MAX_ANGULAR_VELOCITY = 2.0  # rad/s
DEFAULT_FRICTION_COEFFICIENT = 0.1  # linear friction
DEFAULT_ANGULAR_DAMPING = 0.2  # angular damping
DEFAULT_MIN_SPEED_THRESHOLD = 0.1  # threshold for idle penalty

# Reward coefficients
DEFAULT_GOAL_BONUS = 100.0
DEFAULT_COLLISION_COST = -50.0
DEFAULT_PROGRESS_REWARD_COEFF = 1.0
DEFAULT_PATH_DEVIATION_COEFF = 0.5
DEFAULT_ENERGY_COEFF = 0.05  # Reduced to encourage more acceleration
DEFAULT_IDLE_PENALTY = -0.1  # Increased to discourage slow movement
DEFAULT_SPEED_REWARD_COEFF = 0.05  # Reward for maintaining reasonable speed
DEFAULT_STEERING_WEIGHT = 0.5


class RobotaxiEnvParams(BaseEnvParams):
    """
    Extended environment parameters with vehicle dynamics.
    
    Inherits all parameters from BaseEnvParams and adds vehicle-specific parameters.
    
    Attributes:
        max_acceleration (float): Maximum acceleration in units/s². Positive value.
        max_steering_angle (float): Maximum steering angle in radians. Range: (0, π].
        max_angular_velocity (float): Maximum angular velocity in rad/s. Positive value.
        friction_coefficient (float): Linear friction coefficient. Range: [0, 1].
            Higher values mean more friction. Applied as: v_new = v_old - friction * v_old * dt
        angular_damping (float): Angular velocity damping coefficient. Range: [0, 1].
            Controls how fast angular velocity approaches target. Higher = faster convergence.
        min_speed_threshold (float): Minimum speed threshold for idle penalty in units/s.
        
        goal_bonus (float): Reward bonus when reaching the goal.
        collision_cost (float): Cost (negative reward) when colliding with obstacles.
        progress_reward_coeff (float): Coefficient for progress reward (distance reduction).
        path_deviation_coeff (float): Coefficient for path deviation penalty.
        energy_coeff (float): Coefficient for energy penalty (aggressive actions).
        idle_penalty (float): Penalty when speed is below min_speed_threshold.
        speed_reward_coeff (float): Coefficient for speed reward (encourages maintaining reasonable speed).
        steering_weight (float): Weight for steering action in energy calculation.
    """
    max_acceleration: float
    max_steering_angle: float
    max_angular_velocity: float
    friction_coefficient: float
    angular_damping: float
    min_speed_threshold: float
    
    # Reward coefficients
    goal_bonus: float
    collision_cost: float
    progress_reward_coeff: float
    path_deviation_coeff: float
    energy_coeff: float
    idle_penalty: float
    speed_reward_coeff: float
    steering_weight: float


class RobotaxiEnvState(BaseEnvState):
    """
    Extended environment state with velocity information.
    
    Inherits all state fields from BaseEnvState and adds vehicle dynamics state.
    
    Attributes:
        velocity (chex.Array): Current linear velocity vector [vx, vy] in units/s.
            Shape: (2,). Components are in world coordinates.
        angular_velocity (chex.Scalar): Current angular velocity in rad/s.
            Positive values = counterclockwise rotation, negative = clockwise.
        prev_distance_to_goal (chex.Scalar): Previous distance to goal in units.
            Used for computing progress reward (distance reduction between steps).
    """
    velocity: chex.Array  # [vx, vy] current velocity
    angular_velocity: chex.Scalar  # current angular velocity
    prev_distance_to_goal: chex.Scalar  # previous distance for progress calculation


class RobotaxiEnvObservation(BaseEnvObservation):
    """
    Extended observation with velocity and angular velocity information.
    
    Inherits all observation fields from BaseEnvObservation and adds vehicle dynamics info.
    
    Attributes:
        velocity (chex.Array): Current linear velocity vector [vx, vy] in units/s.
            Shape: (2,). Components are in world coordinates.
        speed (chex.Scalar): Magnitude of velocity (speed) in units/s.
            Computed as: ||velocity|| = sqrt(vx² + vy²)
        angular_velocity (chex.Scalar): Current angular velocity in rad/s.
            Positive values = counterclockwise rotation, negative = clockwise.
    """
    velocity: chex.Array  # [vx, vy] current velocity
    speed: chex.Scalar  # magnitude of velocity
    angular_velocity: chex.Scalar  # current angular velocity

    def as_vector(self) -> chex.Array:
        """
        Concatenate all components into a single flat observation vector.
        
        Returns:
            chex.Array: Flattened observation vector containing:
                - Base observation components (distance_to_path, direction_of_path, collision_rays)
                - velocity (2 values)
                - speed (1 value)
                - angular_velocity (1 value)
        """
        base_vector = super().as_vector()
        # Flatten all arrays to 1D for concatenation
        velocity = self.velocity.flatten()
        speed_scalar = jnp.atleast_1d(self.speed).flatten()
        angular_vel_scalar = jnp.atleast_1d(self.angular_velocity).flatten()
        return jnp.concatenate(
            [
                base_vector,
                velocity,
                speed_scalar,
                angular_vel_scalar,
            ],
            axis=0,
        )


class RobotaxiEnv(BaseEnv):

    @staticmethod
    def init_params(
        key: chex.PRNGKey,
        map_id: int,
        max_steps: int,
        path_length: int,
        discretization_scale: int = 1,
        perception_radius: float = 5,
        num_ray_sensors: float = 16,
        fov: float = 3.14159,
        fps: float = 60,
        max_acceleration: float = DEFAULT_MAX_ACCELERATION,
        max_steering_angle: float = DEFAULT_MAX_STEERING_ANGLE,
        max_angular_velocity: float = DEFAULT_MAX_ANGULAR_VELOCITY,
        friction_coefficient: float = DEFAULT_FRICTION_COEFFICIENT,
        angular_damping: float = DEFAULT_ANGULAR_DAMPING,
        min_speed_threshold: float = DEFAULT_MIN_SPEED_THRESHOLD,
        goal_bonus: float = DEFAULT_GOAL_BONUS,
        collision_cost: float = DEFAULT_COLLISION_COST,
        progress_reward_coeff: float = DEFAULT_PROGRESS_REWARD_COEFF,
        path_deviation_coeff: float = DEFAULT_PATH_DEVIATION_COEFF,
        energy_coeff: float = DEFAULT_ENERGY_COEFF,
        idle_penalty: float = DEFAULT_IDLE_PENALTY,
        speed_reward_coeff: float = DEFAULT_SPEED_REWARD_COEFF,
        steering_weight: float = DEFAULT_STEERING_WEIGHT,
    ) -> Tuple[RobotaxiEnvParams, RobotaxiEnvState]:
        """
        Initialize Robotaxi environment parameters and initial state.
        
        Creates environment parameters with vehicle dynamics and initializes the state
        with zero velocities. All dynamic parameters are validated for correctness.
        
        Args:
            key: JAX PRNG key for random number generation.
            map_id: Index of the map to use (from BaseTaskSampler).
            max_steps: Maximum number of steps per episode.
            path_length: Length of the path array for navigation.
            discretization_scale: Discretization scale for pathfinding (must be 1).
            perception_radius: Maximum perception radius for ray sensors (units).
            num_ray_sensors: Number of ray sensors for obstacle detection.
            fov: Field of view for ray sensors in radians.
            fps: Frames per second (controls step_size = 1/fps).
            max_acceleration: Maximum acceleration in units/s² (must be > 0).
            max_steering_angle: Maximum steering angle in radians (must be in (0, π]).
            max_angular_velocity: Maximum angular velocity in rad/s (must be > 0).
            friction_coefficient: Linear friction coefficient [0, 1].
            angular_damping: Angular velocity damping [0, 1].
            min_speed_threshold: Minimum speed threshold for idle penalty (units/s).
            goal_bonus: Reward when reaching goal.
            collision_cost: Cost (negative reward) for collisions.
            progress_reward_coeff: Coefficient for progress reward.
            path_deviation_coeff: Coefficient for path deviation penalty.
            energy_coeff: Coefficient for energy penalty.
            idle_penalty: Penalty for low speed.
            steering_weight: Weight for steering in energy calculation.
        
        Returns:
            Tuple of (RobotaxiEnvParams, RobotaxiEnvState): Environment parameters and initial state.
        
        Raises:
            ValueError: If any parameter is out of valid range.
            Exception: If discretization_scale != 1.
        
        Example:
            >>> key = jax.random.PRNGKey(0)
            >>> params, state = RobotaxiEnv.init_params(key, map_id=0, max_steps=100, path_length=50)
        """
        
        if discretization_scale != 1:
            raise Exception("discretization_scale != 1 is not implemented!")

        # Validate dynamic parameters
        if max_acceleration <= 0:
            raise ValueError(f"max_acceleration must be positive, got {max_acceleration}")
        if max_steering_angle <= 0 or max_steering_angle > jnp.pi:
            raise ValueError(
                f"max_steering_angle must be in (0, π], got {max_steering_angle}"
            )
        if max_angular_velocity <= 0:
            raise ValueError(
                f"max_angular_velocity must be positive, got {max_angular_velocity}"
            )
        if friction_coefficient < 0 or friction_coefficient > 1:
            raise ValueError(
                f"friction_coefficient must be in [0, 1], got {friction_coefficient}"
            )
        if angular_damping < 0 or angular_damping > 1:
            raise ValueError(
                f"angular_damping must be in [0, 1], got {angular_damping}"
            )
        if min_speed_threshold < 0:
            raise ValueError(
                f"min_speed_threshold must be non-negative, got {min_speed_threshold}"
            )
        if fps <= 0:
            raise ValueError(f"fps must be positive, got {fps}")
        if perception_radius <= 0:
            raise ValueError(
                f"perception_radius must be positive, got {perception_radius}"
            )

        task = BaseTaskSampler(map_id)
        
        # Create extended params directly with all fields
        env_params = RobotaxiEnvParams(
            # Base params
            max_steps_in_episode=max_steps,
            fps=fps,
            step_size=1 / fps,
            map_height_width=(task.height, task.width),
            nav_grid_shape_dtype=(
                (task.height * discretization_scale, task.width * discretization_scale),
                jnp.float32,
            ),
            path_array_shape_dtype=((path_length, 2), jnp.float32),
            discretization_scale=discretization_scale,
            perception_radius=perception_radius,
            agent_FOV=fov,
            num_ray_sensors=num_ray_sensors,
            # Robotaxi-specific params
            max_acceleration=max_acceleration,
            max_steering_angle=max_steering_angle,
            max_angular_velocity=max_angular_velocity,
            friction_coefficient=friction_coefficient,
            angular_damping=angular_damping,
            min_speed_threshold=min_speed_threshold,
            goal_bonus=goal_bonus,
            collision_cost=collision_cost,
            progress_reward_coeff=progress_reward_coeff,
            path_deviation_coeff=path_deviation_coeff,
            energy_coeff=energy_coeff,
            idle_penalty=idle_penalty,
            speed_reward_coeff=speed_reward_coeff,
            steering_weight=steering_weight,
        )

        shape, dtype = env_params.path_array_shape_dtype

        convert_to_world_f = partial(
            utils.convert_to_world_view, map_shape=env_params.map_height_width
        )
        convert_to_world_vmap = jax.vmap(convert_to_world_f, in_axes=(0))

        goal_pos = convert_to_world_f(task.goal_pos).astype(jnp.float32)
        
        init_state = RobotaxiEnvState(
            time=jnp.asarray(0),
            goal_pos=goal_pos,
            agent_pos=convert_to_world_f(task.agent_pos).astype(jnp.float32),
            agent_forward_dir=task.agent_forward_dir.astype(jnp.float32),
            static_obstacles=convert_to_world_vmap(task.static_obstacles).astype(
                jnp.float32
            ),
            kinematic_obstacles=convert_to_world_vmap(task.kinematic_obstacles).astype(
                jnp.float32
            ),
            kinematic_obst_velocities=task.kinematic_obst_velocities.astype(
                jnp.float32
            ),
            path_array=jnp.zeros(shape=shape, dtype=dtype),
            velocity=jnp.array([0.0, 0.0], dtype=jnp.float32),
            angular_velocity=jnp.asarray(0.0, dtype=jnp.float32),
            prev_distance_to_goal=jnp.linalg.norm(
                convert_to_world_f(task.agent_pos) - goal_pos
            ),
        )
        
        obstacles = jnp.concatenate(
            [init_state.static_obstacles, init_state.kinematic_obstacles], axis=0
        )
        path_array = BaseEnv._find_path(
            init_state.agent_pos, init_state.goal_pos, obstacles, env_params
        )
        init_state = equinox.tree_at(lambda t: t.path_array, init_state, path_array)

        return env_params, init_state

    @staticmethod
    @partial(jax.jit, static_argnames=("env_params",))
    def reset(
        key: chex.PRNGKey,
        env_params: RobotaxiEnvParams,
        init_state: RobotaxiEnvState | None,
    ) -> Tuple[chex.Array, RobotaxiEnvState]:
        """
        Reset environment to initial state.
        
        Resets velocities (linear and angular) to zero and recalculates initial
        distance to goal for progress tracking.
        
        Args:
            key: JAX PRNG key (currently unused but required for interface consistency).
            env_params: Environment parameters.
            init_state: Initial state to reset to. Must not be None.
        
        Returns:
            Tuple of (observation, state): Initial observation and reset state.
        
        Raises:
            Exception: If init_state is None.
        """
        
        if init_state is not None:
            state = init_state
            # Reset velocities
            state = equinox.tree_at(
                lambda t: t.velocity, state, jnp.array([0.0, 0.0], dtype=jnp.float32)
            )
            state = equinox.tree_at(
                lambda t: t.angular_velocity, state, jnp.asarray(0.0, dtype=jnp.float32)
            )
            # Reset distance tracking
            state = equinox.tree_at(
                lambda t: t.prev_distance_to_goal,
                state,
                jnp.linalg.norm(state.agent_pos - state.goal_pos),
            )
        else:
            raise Exception("init_state is None is Not implemented!")
            
        obs = RobotaxiEnv.get_observation(state, env_params)
        return obs, state

    @staticmethod
    @partial(jax.jit, static_argnames=("env_params",))
    def _apply_dynamics(
        agent_pos: chex.Array,
        agent_forward_dir: chex.Array,
        velocity: chex.Array,
        angular_velocity: chex.Scalar,
        action: chex.Array,  # [acceleration, steering_angle]
        env_params: RobotaxiEnvParams,
    ) -> Tuple[chex.Array, chex.Array, chex.Array, chex.Scalar]:
        """
        Apply vehicle dynamics: acceleration, steering, friction.
        
        Implements a simplified kinematic vehicle model with the following physics:
        
        **Angular Velocity Update:**
        - Target angular velocity: ω_target = (steering_cmd / max_steering) * max_ω
        - With damping: ω_new = (1 - damping*dt) * ω_old + (damping*dt) * ω_target
        
        **Orientation Update:**
        - Angle change: Δθ = ω_new * dt
        - New direction: dir_new = rotate_2d(dir_old, Δθ)
        
        **Velocity Update:**
        - Acceleration vector: a = acceleration_cmd * dir_new
        - With friction: v_new = v_old + (a - friction * v_old) * dt
        
        **Position Update:**
        - pos_new = pos_old + v_new * dt
        
        Args:
            agent_pos: Current agent position [x, y] in world coordinates.
            agent_forward_dir: Current forward direction vector [dx, dy], normalized.
            velocity: Current velocity vector [vx, vy] in units/s.
            angular_velocity: Current angular velocity in rad/s.
            action: Action vector [acceleration, steering_angle].
                - acceleration: in [-max_acceleration, max_acceleration] (units/s²)
                - steering_angle: in [-max_steering_angle, max_steering_angle] (radians)
            env_params: Environment parameters containing dynamic constants.
        
        Returns:
            Tuple of (new_agent_pos, new_agent_forward_dir, new_velocity, new_angular_velocity):
                - new_agent_pos: Updated position [x, y]
                - new_agent_forward_dir: Updated normalized direction vector [dx, dy]
                - new_velocity: Updated velocity vector [vx, vy]
                - new_angular_velocity: Updated angular velocity (scalar)
        """
        dt = env_params.step_size
        acceleration_cmd = action[0]
        steering_angle_cmd = action[1]
        
        # Clamp actions to limits
        acceleration_cmd = jnp.clip(
            acceleration_cmd, -env_params.max_acceleration, env_params.max_acceleration
        )
        steering_angle_cmd = jnp.clip(
            steering_angle_cmd,
            -env_params.max_steering_angle,
            env_params.max_steering_angle,
        )
        
        # Update angular velocity based on steering
        # steering_angle_cmd is normalized, multiply by max_angular_velocity
        # Add epsilon to prevent division by zero
        max_steering_abs = jnp.abs(env_params.max_steering_angle) + 1e-8
        target_angular_velocity = (
            steering_angle_cmd / max_steering_abs
        ) * env_params.max_angular_velocity
        # Apply damping and move towards target
        # Clamp damping factor to prevent negative values or values > 1
        damping_factor = jnp.clip(env_params.angular_damping * dt, 0.0, 1.0)
        new_angular_velocity = (
            angular_velocity * (1.0 - damping_factor)
            + target_angular_velocity * damping_factor
        )
        
        # Update orientation based on angular velocity
        angle_change = new_angular_velocity * dt
        new_agent_forward_dir = utils.rotate_2d(agent_forward_dir, angle_change)
        new_agent_forward_dir = new_agent_forward_dir / (
            jnp.linalg.norm(new_agent_forward_dir) + 1e-8
        )
        
        # Apply acceleration along current direction
        acceleration_vector = acceleration_cmd * new_agent_forward_dir
        
        # Update velocity: v_new = v + a*dt - friction*v*dt
        new_velocity = (
            velocity
            + acceleration_vector * dt
            - env_params.friction_coefficient * velocity * dt
        )
        
        # Update position based on velocity
        new_agent_pos = agent_pos + new_velocity * dt
        
        return new_agent_pos, new_agent_forward_dir, new_velocity, new_angular_velocity

    @staticmethod
    @partial(jax.jit, static_argnames=("env_params",))
    def _compute_reward(
        env_state: RobotaxiEnvState,
        new_env_state: RobotaxiEnvState,
        action: chex.Array,
        goal_reached: chex.Array,
        collision: chex.Array,
        obs: RobotaxiEnvObservation,
        env_params: RobotaxiEnvParams,
    ) -> chex.Scalar:
        """
        Compute reward based on goal, collision, progress, path deviation, and energy.
        
        Reward components:
        1. Goal bonus: Large positive reward when goal is reached
        2. Collision cost: Large negative reward when collision occurs
        3. Progress reward: Reward proportional to distance reduction to goal
        4. Path deviation penalty: Penalty for deviating from optimal path
        5. Energy penalty: Penalty for aggressive actions (high acceleration/steering)
        6. Idle penalty: Penalty for very low speed (to encourage movement)
        7. Speed reward: Reward for maintaining reasonable speed (encourages faster movement)
        8. Speed safety penalty: Penalty for excessive speed (safety constraint)
        9. Smoothness penalty: Penalty for large action magnitudes (encourages smooth control)
        10. Path following reward: Reward for moving along path direction
        
        Formula:
            reward = goal_bonus * (goal_reached ? 1 : 0)
                   + collision_cost * (collision ? 1 : 0)
                   + progress_coeff * (old_distance - new_distance)
                   - path_deviation_coeff * distance_to_path
                   - energy_coeff * (|acceleration| + steering_weight * |steering|)
                   + idle_penalty * (speed < threshold ? 1 : 0)
                   + speed_reward_coeff * speed
                   + speed_penalty * (speed > safe_limit ? 1 : 0)
                   + smoothness_penalty * (|acceleration| + |steering|)
                   + path_following_reward * max(velocity · path_direction, 0)
        
        Args:
            env_state: Previous environment state (for progress calculation).
            new_env_state: New environment state after step.
            action: Action taken [acceleration, steering_angle].
            goal_reached: Boolean indicating if goal was reached.
            collision: Boolean indicating if collision occurred.
            obs: Current observation (contains distance_to_path).
            env_params: Environment parameters with reward coefficients.
        
        Returns:
            chex.Scalar: Computed reward value.
        """
        
        # Goal bonus
        goal_bonus = jnp.where(goal_reached, env_params.goal_bonus, 0.0)
        
        # Collision cost
        collision_cost = jnp.where(collision, env_params.collision_cost, 0.0)
        
        # Progress reward (change in distance to goal)
        distance_to_goal = jnp.linalg.norm(new_env_state.agent_pos - new_env_state.goal_pos)
        progress = env_state.prev_distance_to_goal - distance_to_goal
        
        # Path deviation penalty
        path_deviation = obs.distance_to_path
        
        # Energy penalty (aggressive actions)
        acceleration_cmd = action[0]
        steering_angle_cmd = action[1]
        action_energy = (
            jnp.abs(acceleration_cmd)
            + jnp.abs(steering_angle_cmd) * env_params.steering_weight
        )
        
        # Idle penalty (if speed too low)
        speed = jnp.linalg.norm(new_env_state.velocity)
        idle_penalty = jnp.where(
            speed < env_params.min_speed_threshold,
            env_params.idle_penalty,
            0.0,
        )
        
        # Speed reward (encourages maintaining reasonable speed)
        # Reward increases with speed up to a reasonable limit
        speed_reward = env_params.speed_reward_coeff * speed
        
        # Speed safety penalty (penalty for too high speed)
        # Encourage safe speeds - penalty increases quadratically with speed
        max_safe_speed = env_params.max_acceleration * 2.0  # Reasonable safe speed limit
        speed_penalty = jnp.where(
            speed > max_safe_speed,
            -0.01 * ((speed - max_safe_speed) ** 2),
            0.0,
        )
        
        # Smoothness penalty (encourages smooth control)
        # Penalty for large action magnitudes
        smoothness_penalty = -0.05 * (jnp.abs(action[0]) + jnp.abs(action[1])) * 0.5
        
        # Path following reward (progress along path, not just distance to goal)
        # Compute progress along path direction
        path_direction = obs.direction_of_path
        velocity_alignment = jnp.dot(new_env_state.velocity, path_direction)
        path_following_reward = 0.1 * jnp.maximum(velocity_alignment, 0.0)  # Only reward moving along path
        
        reward = (
            goal_bonus
            + collision_cost
            + env_params.progress_reward_coeff * progress
            - env_params.path_deviation_coeff * path_deviation
            - env_params.energy_coeff * action_energy
            + idle_penalty
            + speed_reward
            + speed_penalty
            + smoothness_penalty
            + path_following_reward
        )
        
        return reward

    @staticmethod
    @partial(jax.jit, static_argnames=("env_params",))
    def step(
        key: chex.PRNGKey,
        env_state: RobotaxiEnvState,
        action: chex.Array,  # [acceleration, steering_angle]
        env_params: RobotaxiEnvParams,
    ) -> Tuple[
        chex.Array, RobotaxiEnvState, chex.Scalar | chex.Array, chex.Array, Dict[Any, Any]
    ]:
        """
        Step the environment with vehicle dynamics.
        
        Executes one simulation step:
        1. Apply vehicle dynamics (acceleration, steering, friction)
        2. Move kinematic obstacles
        3. Check termination conditions (goal, collision, timeout)
        4. Update path array (every second)
        5. Compute observation and reward
        
        Args:
            key: JAX PRNG key (currently unused but required for interface consistency).
            env_state: Current environment state.
            action: Action vector [acceleration, steering_angle].
                - acceleration: in [-max_acceleration, max_acceleration] (units/s²)
                - steering_angle: in [-max_steering_angle, max_steering_angle] (radians)
            env_params: Environment parameters.
        
        Returns:
            Tuple of (observation, new_state, reward, done, info):
                - observation: RobotaxiEnvObservation with state information
                - new_state: Updated RobotaxiEnvState
                - reward: Computed reward (scalar)
                - done: Boolean indicating episode termination
                - info: Dictionary with additional information (time, speed, etc.)
        """
        
        # Apply vehicle dynamics
        (
            new_agent_pos,
            new_agent_forward_dir,
            new_velocity,
            new_angular_velocity,
        ) = RobotaxiEnv._apply_dynamics(
            env_state.agent_pos,
            env_state.agent_forward_dir,
            env_state.velocity,
            env_state.angular_velocity,
            action,
            env_params,
        )

        # Move kinematic obstacles
        kinematic_obstacles = BaseEnv._move_kinematic_obstacles(env_state, env_params)
        
        # Concatenate static and dynamic obstacles (after moving kinematic obstacles)
        obstacles = jnp.concatenate(
            [env_state.static_obstacles, kinematic_obstacles], axis=0
        )

        # Check Done conditions (after movement)
        goal_done = BaseEnv._check_goal(new_agent_pos, env_state.goal_pos)
        collision_done = BaseEnv._check_collisions(new_agent_pos, obstacles)
        time_done = env_state.time >= env_params.max_steps_in_episode

        done = jnp.logical_or(goal_done, jnp.logical_or(collision_done, time_done))

        # Increment time
        new_time = env_state.time + 1

        # Update path array every second
        pred = jnp.mod(new_time, env_params.fps)
        path_array = jax.lax.cond(
            pred,
            lambda _: BaseEnv._find_path(
                new_agent_pos, env_state.goal_pos, obstacles, env_params
            ),
            lambda _: env_state.path_array,
            None,
        )

        # Calculate new distance to goal for progress tracking
        distance_to_goal = jnp.linalg.norm(new_agent_pos - env_state.goal_pos)

        # Create new state
        new_state = RobotaxiEnvState(
            time=new_time,
            goal_pos=env_state.goal_pos,
            agent_pos=new_agent_pos,
            agent_forward_dir=new_agent_forward_dir,
            static_obstacles=env_state.static_obstacles,
            kinematic_obstacles=kinematic_obstacles,
            kinematic_obst_velocities=env_state.kinematic_obst_velocities,
            path_array=path_array,
            velocity=new_velocity,
            angular_velocity=new_angular_velocity,
            prev_distance_to_goal=distance_to_goal,
        )

        # Get observation
        obs = RobotaxiEnv.get_observation(new_state, env_params)

        # Compute reward
        reward = RobotaxiEnv._compute_reward(
            env_state, new_state, action, goal_done, collision_done, obs, env_params
        )

        info = {
            "time": new_time,
            "distance_to_path": obs.distance_to_path,
            "direction_of_path": obs.direction_of_path,
            "speed": jnp.linalg.norm(new_velocity),
            "angular_velocity": new_angular_velocity,
        }

        return obs, new_state, reward, done, info

    @staticmethod
    def get_observation(
        env_state: RobotaxiEnvState, env_params: RobotaxiEnvParams
    ) -> RobotaxiEnvObservation:
        """
        Get observation including base observation and velocity information.
        
        Combines base observation (from BaseEnv) with vehicle dynamics information.
        
        Args:
            env_state: Current environment state.
            env_params: Environment parameters.
        
        Returns:
            RobotaxiEnvObservation containing:
                - Base observation: distance_to_path, direction_of_path, collision_rays
                - Velocity: [vx, vy] velocity vector in units/s
                - Speed: ||velocity|| magnitude in units/s
                - Angular velocity: angular velocity in rad/s
        """
        
        # Get base observation
        base_obs = BaseEnv.get_observation(env_state, env_params)
        
        # Calculate velocity metrics
        velocity = env_state.velocity
        speed = jnp.linalg.norm(velocity)
        angular_velocity = env_state.angular_velocity

        return RobotaxiEnvObservation(
            distance_to_path=base_obs.distance_to_path,
            direction_of_path=base_obs.direction_of_path,
            collision_rays=base_obs.collision_rays,
            velocity=velocity,
            speed=speed,
            angular_velocity=angular_velocity,
        )

