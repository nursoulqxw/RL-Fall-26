# Lab 3 Report: Improving DQN

**Notebook:** `RL_Lab_3_Starter.ipynb` (all cells executed) · **Seed:** `np.random.seed(42)` · **Versions:** Python 3.14.7, NumPy 2.5.4, PyTorch 2.15.0, Matplotlib 3.11.2

## Task A: DQN vs Double DQN targets

Next-state Q-values: online = [8, 6], target = [5, 9], r = 1, γ = 0.9.

| | Calculation | Target |
|---|---|---|
| DQN | 1 + 0.9 · max(5, 9) = 1 + 8.1 | **9.1** |
| Double DQN | online picks argmax(8, 6) = a₀ → 1 + 0.9 · Q_target(a₀) = 1 + 0.9 · 5 | **5.5** |
| Terminal (done = True), both | 1 + 0.9 · (1 − 1) · … = r | **1.0** |

The targets differ because DQN uses the same network to choose and to score the next action, so it always takes the biggest value, even when that value is big only because of an estimation error. Double DQN lets the online network choose and the target network score, so an error is only reused if both networks make the same mistake.

## Task B: Target network update

Old target = [0, 2], online = [10, 6], τ = 0.1.

- **Hard:** θ⁻ ← θ = **[10, 6]**. I used `.clone()` and checked that changing the copy doesn't change the online parameters.
- **Soft:** θ⁻ ← 0.1·[10, 6] + 0.9·[0, 2] = **[1.0, 2.4]**. After 5 soft updates the target is [4.10, 3.64], and after 30 it is [9.58, 5.83].

The target network keeps the TD target y = r + γ max Q(s′) fixed (hard) or slowly changing (soft). Without it, every update would also change the target, so the network would be chasing a moving target and could oscillate or diverge.

## Task C: Prioritized replay

Priorities [1, 2, 3], N = 3.

- **α = 0:** P = [1/3, 1/3, 1/3]. This is uniform replay, and the priorities are ignored.
- **α = 1:** P = [1/6, 2/6, 3/6] = **[0.167, 0.333, 0.5]**
- **Weights, β = 0.5:** (N·P)^(−0.5) = [0.5, 1, 1.5]^(−0.5) = [1.414, 1, 0.816]. Divided by the max, this gives **[1.0, 0.707, 0.577]**.

**Transition 3** is sampled most often (50%), and it also gets the **smallest weight** (0.577). PER over-samples it, so its updates are scaled down to correct the bias.

## Task D: Noisy-Q simulation (n = 3000)

Two actions with the same true Q = 5, so the true target is 0.9 · 5 = **4.5**. Independent Gaussian noise (std 1.5) is added to the online and target estimates.

| | Mean target | Bias |
|---|---|---|
| Standard DQN | **5.259** | **+0.759** |
| Double DQN | **4.486** | **−0.014** |

![target distributions](figures/target_distributions.png)

Taking the max of noisy values picks the positive errors, so the DQN distribution is shifted right (overestimation). Double DQN chooses and scores the action with independent noise, so it is almost unbiased, but a bit wider (std 1.34 vs 1.11). This is only a demonstration of target bias. It has no environment, no learning, and only made-up, independent noise for a single step. Real DQN errors are correlated, change during training and add up through bootstrapping, so this doesn't show that Double DQN scores higher on CartPole.

## Task E: Reflection

The **target network** fixes the "moving target" problem. The TD target is computed with a frozen copy of the network, so it doesn't change after every gradient step. In Task B, a soft update with τ = 0.1 moved the target only from [0, 2] to [1.0, 2.4], so it follows the online network slowly and smoothly.

**Double DQN** fixes overestimation. Standard DQN uses the same noisy values to choose and to score the next action. In my simulation the true target was 4.5, but standard DQN gave 5.26 on average (+0.76 bias), while Double DQN gave 4.49. In Task A the difference was even bigger: 9.1 vs 5.5.

**PER** fixes wasted updates, because transitions with big TD errors are replayed more often. But it adds complexity: storing and updating a priority for every transition, a special data structure for fast sampling, and two more hyperparameters (α, β). The sampling also becomes biased, so we need importance weights (in Task C, the most frequent transition got weight 0.577).

A **simple DQN baseline** can be better for small, easy tasks like CartPole, for debugging, or when compute and time are limited. It has fewer hyperparameters and fewer places for bugs.
