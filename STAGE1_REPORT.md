# Report Stage 1: Vehicle Dynamics Model

## Dynamics Model

### Model Description

I implemented a simplified kinematic vehicle model with the following components:

**Actions:**
The agent controls two continuous actions:
- **Acceleration** (range: -max_acceleration to +max_acceleration, default +-2.0 units/s**2) - applied along the agent's current facing direction
- **Steering angle** (range: -max_steering_angle to +max_steering_angle, default +-0.5 radians = +-28.6) - controls the desired rotation rate

**State variables:**
The state extends the base environment state with:
- `velocity` [vx, vy] - linear velocity vector in units/second
- `angular_velocity` - angular velocity in radians/second
- `prev_distance_to_goal` - used for computing progress rewards

**Dynamics equations:**
1. **Angular velocity update:** The target angular velocity is computed from steering command, then current angular velocity smoothly approaches it with damping: `ω_new = (1 - damping*dt) * ω_old + (damping*dt) * ω_target`

2. **Orientation update:** The facing direction rotates by `angular_velocity * dt`

3. **Linear velocity update:** Acceleration is applied along the facing direction, with friction: `v_new = v_old + (acceleration * direction - friction * v_old) * dt`

4. **Position update:** Position changes based on velocity: `pos_new = pos_old + v_new * dt`

**Forces:**
- **Friction** (default coefficient: 0.1) - applies constant velocity reduction, making movement more controllable and realistic
- **Angular damping** (default coefficient: 0.2) - controls how quickly angular velocity reaches target, making turns smoother without sudden jerks

### Justification

This model was chosen because:

1. **Realism:** The model accounts for inertia and momentum, requiring the agent to plan ahead rather than making instant movements. This makes the task more challenging but also more applicable to real-world scenarios.

2. **Controllability:** By using friction and damping, I prevent the agent from making unrealistic movements while still allowing smooth control. The agent must learn to balance acceleration and steering.

3. **Learning signal:** The dynamics create natural constraints that help guide learning - the agent must learn to account for momentum when turning and to manage speed correctly.

## Reward Function

### Function Description

The reward function combines multiple components to guide the agent toward the goal efficiently and safely:

1. **Goal bonus:** +100.0 when reaching the goal - the primary objective
2. **Collision cost:** -50.0 when colliding with obstacles - encourages obstacle avoidance
3. **Progress reward:** 1.0 * (old_distance - new_distance) - rewards getting closer to the goal at each step
4. **Path deviation penalty:** -0.5 * distance_to_path - encourages following the optimal path found by pathfinding
5. **Energy penalty:** -0.1 * (|acceleration| + 0.5 * |steering|) - encourages smooth, efficient movements
6. **Idle penalty:** -0.01 when speed < 0.1 units/s - prevents the agent from stopping
7. **Speed safety penalty:** quadratic penalty for excessive speed - promotes safe, controlled movement
8. **Smoothness penalty:** -0.05 * (|acceleration| + |steering|) * 0.5 - further encourages smooth control
9. **Path following reward:** 0.1 * max(velocity · path_direction, 0) - rewards moving along the path direction

The final reward is the sum of all these components.

### Justification

This multi-component reward function was designed because:

1. **Sparse vs dense rewards:** A sparse reward (only at goal) would make learning extremely slow. By providing feedback at every step through progress and path following rewards, I give the agent immediate guidance.

2. **Multiple objectives:** The agent needs to balance several objectives: reach the goal quickly, avoid obstacles, follow a good path, and use smooth control. Each component addresses one aspect of desired behavior.

3. **Scale balancing:** I set goal bonus (+100) and collision cost (-50) as the largest components to emphasize the primary objectives. Progress and path rewards are smaller but constant, providing steady guidance. Penalties are small enough not to overwhelm the positive signals.

## Difficulties and Solutions

### Problem 1: Array Dimension Mismatches

**Problem:** When concatenating observation components into a vector, scalar values caused "Zero-dimensional arrays cannot be concatenated" errors.

**Solution:** Modified the `as_vector()` methods in both `BaseEnvObservation` and `RobotaxiEnvObservation` to explicitly flatten scalar values using `jnp.atleast_1d(...).flatten()` before concatenation.

**Impact:** This fix was crucial for the environment to work correctly, as observations are the primary interface betIen the environment and any learning algorithm.

### Problem 2: Inverted Steering Controls

**Problem:** Initial implementation had steering controls that felt inverted to demo during manual testing.

**Solution:** Fixed the steering direction in the renderer's `handle_keys()` method and updated documentation to match the corrected behavior.

**Impact:** While this didn't affect the environment logic itself, it improved the user experience during manual testing and debugging.

### Problem 3: Numerical Stability

**Problem:** Potential division by zero errors in dynamics calculations, especially when normalizing direction vectors.

**Solution:** Added small epsilon values (1e-8) to denominators in normalization operations and velocity calculations to prevent division by zero while maintaining numerical accuracy.

**Impact:** Made the simulation more robust and prevented crashes from edge cases in the dynamics calculations.

### Problem 4: Parameter Validation

**Problem:** Invalid parameters (negative values, out-of-range values) could cause undefined behavior.

**Solution:** Added comprehensive parameter validation in `init_params()` with clear error messages for invalid values (e.g., friction coefficient must be in [0, 1], accelerations must be positive).

**Impact:** Early detection of configuration errors helps prevent bugs and makes the code more user-friendly.

### Problem 5: Understanding Auto-Reset Behavior

**Problem:** During testing, episodes would reset unexpectedly, making it unclear what caused the reset (collision, goal, or timeout).

**Solution:** Improved diagnostics in testing scripts to clearly show the reason for episode termination. This helped understand that resets were due to collisions or timeouts, not bugs.

**Impact:** Better understanding of environment behavior during development and testing phases.

## Results and Reproduction

### Results

The implemented dynamics model creates a realistic vehicle movement system where:
- The agent must account for velocity and inertia when planning movements
- Smooth acceleration and steering are rewarded
- The agent cannot make instant direction changes, requiring anticipation

The reward function successfully guides learning toward goal achievement with obstacle avoidance.

### Video Results

To visualize the environment with vehicle dynamics, run:

```bash
python src/test_robotaxi.py
```

This opens an interactive window where you can manually control the agent and see the dynamics in action. You'll see:
- Agent position (blue dot) moving with realistic physics
- Velocity vector (red line) showing movement direction and speed
- Facing direction (yellow line)
- How the agent responds to acceleration and steering commands

To save a video of manual control, use:

```bash
python src/test_robotaxi.py --save_video
```

An example video demonstrating manual control of the vehicle dynamics can be found at: `videos/manual_control_stage1.gif`

![Manual Control Video](videos/manual_control_stage1.gif)

### Reproduction Instructions

**Running the environment:**

1. **Interactive testing (with visualization):**
```bash
python src/test_robotaxi.py
```
Controls: W/S for acceleration, A/D for steering.

2. **Automated testing:**
```bash
python src/test_robotaxi_manual.py
```
Runs automated tests for dynamics, friction, and reward function.
