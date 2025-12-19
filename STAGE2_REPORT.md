# Report Stage 2: Reinforcement Learning

## Experimental Setup and RL Model

### Algorithm Choice: PPO

I chose PPO (Proximal Policy Optimization) for this task because it works well with continuous action spaces, provides stable learning through policy update clipping, and allows efficient use of collected data through multiple update epochs.

### Architecture: Actor-Critic

The model uses an Actor-Critic architecture with two neural networks:

**Actor:**
- Selects actions based on observations
- Input: observation vector (dimension depends on number of rays, 71 values)
- Output: mean and standard deviation for a Gaussian action distribution
- Actions are sampled from this distribution, allowing exploration

**Critic:**
- Estimates the value of the current state
- Input: the same observation vector
- Output: a scalar value estimate V(s)
- Helps determine which actions will lead to good future outcomes

Both networks use fully connected layers:
- Hidden layers: 128 neurons, then 64 neurons
- Activation: ReLU
- Actor output uses tanh to limit mean actions to [-1, 1] range

### Hyperparameters

**Training:**
- Actor learning rate: 3e-4
- Critic learning rate: 3e-4
- Optimizer: Adam

**PPO parameters:**
- Discount factor: 0.99
- GAE lambda: 0.95
- Clip epsilon: 0.2
- Value loss coefficient: 0.5
- Entropy coefficient: 0.01

**Training structure:**
- Parallel environments: 16
- Steps per iteration: 64
- Update epochs: 2
- Batch size: 128
- Training iterations: 1000

**Environment:**
- Map ID: 1
- Maximum steps per episode: 10000

## Computational Optimizations

To speed up training, I applied several optimizations:

### 1. JIT Compilation

I used JAX's `@jax.jit` decorator to compile key functions for faster execution:
- `compute_gae` - Generalized Advantage Estimation computation
- `normalize_advantages` - advantage normalization
- `compute_ppo_loss` - PPO loss function computation

It helps code execute significantly faster, especially on repeated calls.

### 2. Vectorization with jax.vmap

Instead of processing data element by element in Python loops, I use `jax.vmap` to process entire batches simultaneously:
- `ActorCritic.get_log_probs_batch` - computes action probabilities for entire batch
- `ActorCritic.get_values_batch` - computes value estimates for entire batch
- `ActorCritic.get_entropy_batch` - computes entropy for entire batch

This allows using CPU/GPU parallelism to process multiple examples simultaneously, providing substantial speedup.

### 3. Parallel Environments

Instead of training sequentially on one environment, I run 16 environments in parallel:
- `VectorizedEnv` wraps multiple environment instances
- Uses `jax.vmap` for parallel step execution across all environments
- This allows collecting 16 times more data in the same time period

### 4. Batch Processing

When updating the model, I process data in batches of size 128 instead of one example at a time:
- Data is split into batches
- Each batch is processed with vectorized operations
- This better utilizes parallel computing capabilities

### Optimization Results

Initially, training was very slow - 25 iterations took about an hour. After applying all optimizations (vectorization, parallel environments, batch processing), training became significantly faster, allowing full training to complete in reasonable time.

## Difficulties and Solutions

### Problem 1: Incorrect Model Updates

**Problem:** When updating the actor, the old entropy was used instead of new entropy, leading to incorrect gradients.

**Solution:** Fixed the actor loss function to compute new entropy with updated actor parameters before using it in the loss function.

**Impact:** Without this fix, the model could train incorrectly or even degrade over time.

### Problem 2: Slow Training

**Problem:** Initially, training was very slow - 25 iterations took about an hour, which would mean 40 hours for 1000 iterations.

**Solution:** Applied several optimizations:
- Replaced Python loops with vectorized operations using `jax.vmap`
- Increased number of parallel environments from 8 to 16
- Optimized batch processing

**Impact:** Training became significantly faster, allowing full experiments to be conducted.

### Problem 3: Model Serialization Issues

**Problem:** Standard pickle couldn't serialize JAX functions and Equinox module structures.

**Solution:** Used `equinox.tree_serialise_leaves` to save only model parameters (weights), and saved model structure separately. When loading, I create a model template and load parameters into it via `equinox.tree_deserialise_leaves`.

**Impact:** This allowed saving and loading model checkpoints for continuing training or evaluation.

### Problem 4: Model Quality Degradation

**Problem:** After a certain number of iterations, the model started performing worse - the agent constantly collided or chose wrong actions.

**Solution:** Discovered and fixed the problem with incorrect gradient computation (Problem 1). It's also important to properly tune hyperparameters, especially learning rate and entropy coefficient, to balance between exploration and exploitation.

**Impact:** After the fix, the model trained more stably, though careful hyperparameter tuning is still needed for optimal results.

### Problem 5: Constant Auto-Resets During Testing

**Problem:** When testing the trained model, episodes constantly ended after a few steps due to collisions.

**Solution:** Improved diagnostics in the evaluation script to see reasons for episode termination (collision, goal reached, timeout). This helped understand that the problem was in training quality, not in testing code.

**Impact:** Improved diagnostics help better understand model behavior and find training problems.

## Results and Reproduction

### Results

**Training metrics:**
During training, I tracked policy loss, value loss, entropy, and average reward. The model learned to control the robot-taxi, accounting for velocity and inertia.

**Model checkpoints:**
Saved model checkpoints are located in the `checkpoints/` directory:
- `checkpoint_100.eqx` - model after 100 iterations
- `checkpoint_200.eqx` - model after 200 iterations
- ... continuing every 100 iterations
- `checkpoint_1000.eqx` - final model after 1000 iterations

Each checkpoint consists of:
- `.eqx` file - model parameters (neural network weights)
- `_metadata.pkl` file - metadata (iteration number)

**Video results:**
To visualize the trained model's behavior, use the evaluation script with visualization:

```bash
python src/eval_ppo.py --checkpoint checkpoints/checkpoint_600.eqx --render --save_video --n_episodes 5
```

**Model performance:**
The training results show that while the agent has learned to move in the correct direction toward the goal, the overall performance still leaves huge room for improvement. The agent demonstrates understanding of the task by moving toward the goal location and attempting to navigate around obstacles. However, episodes often end in collisions before reaching the goal, indicating that further training or hyperparameter tuning would be beneficial. The best performing checkpoint was at iteration 600, which shows the most promising behavior in terms of goal-directed movement.

An example video showing the agent's behavior can be found at: `videos/episode_1_iter_600.gif`

![Agent Behavior Video](videos/episode_1_iter_600.gif)

### Reproduction Instructions

**Training:**
```bash
# Basic training
python src/train_ppo.py

# With custom parameters
python src/train_ppo.py --n_iterations 1000 --n_envs 16 --n_steps 64 --map_id 1
```

Checkpoints are automatically saved to `checkpoints/` directory every 100 iterations (configurable via `--save_freq`).

**Evaluation:**
```bash
# With visualization
python src/eval_ppo.py --checkpoint checkpoints/checkpoint_1000.eqx --render --n_episodes 5

# Without visualization (metrics only)
python src/eval_ppo.py --checkpoint checkpoints/checkpoint_1000.eqx --n_episodes 20
```
