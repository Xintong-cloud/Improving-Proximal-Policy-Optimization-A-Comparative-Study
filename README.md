# Proximal Policy Optimization (PPO) — Comparative Study

![Python](https://img.shields.io/badge/Python-3.10-blue.svg)
![PyTorch](https://img.shields.io/badge/PyTorch-2.0+-red.svg)
![License](https://img.shields.io/badge/License-MIT-green.svg)

A comprehensive comparative study of PPO and its modifications on standard RL benchmarks (CartPole-v1, LunarLander-v3), along with baseline comparisons against Random, REINFORCE, DQN, and A2C.

---

## 📋 Project Overview

This project investigates the performance of **Proximal Policy Optimization (PPO)** and seven algorithmic modifications against multiple reinforcement learning baselines. All experiments are conducted in the [Gymnasium](https://gymnasium.farama.org/) framework using PyTorch.

### Algorithms Implemented

| Algorithm | File | Description |
|-----------|------|-------------|
| **Random** | `baseline/random_*.py` | Uniform random action selection (performance baseline) |
| **REINFORCE** | `baseline/reinforce_*.py` | Vanilla policy gradient with Monte Carlo return |
| **DQN** | `baseline/dqn_*.py` | Deep Q-Network with experience replay and target network |
| **A2C** | `baseline/a2c_*.py` | Advantage Actor-Critic with shared network |
| **PPO (Baseline)** | `ppo/original/ppo.py` | Original PPO with GAE, clipping, and entropy bonus |
| **PPO + 7 Modifications** | `ppo/improvements/ppo_*.py` | Architectural and hyperparameter variants |

---

## 🏗️ Project Structure

```
PPO_main/
│
├── ppo/                          # PPO implementations
│   ├── original/
│   │   └── ppo.py               # Baseline PPO (Schulman et al., 2017)
│   └── improvements/
│       ├── ppo_larger_network.py      # Larger network (hidden=256)
│       ├── ppo_adaptive_epsilon.py    # Adaptive clipping range
│       ├── ppo_value_clip.py          # Separate critic + value clipping
│       ├── ppo_reward_scaling.py     # Running mean/std reward normalization
│       ├── ppo_no_entropy.py         # Ablation: no entropy bonus
│       ├── ppo_gradient_accumulation.py # More epochs, smaller batches
│       └── ppo_higher_lr.py          # Higher learning rate (1e-3)
│
├── baseline/                    # Baseline RL algorithms
│   ├── random_cartpole_demo.py
│   ├── random_lunarlander_demo.py
│   ├── reinforce_cartpole_demo.py
│   ├── reinforce_lunarlander_demo.py
│   ├── dqn_cartpole_demo.py
│   ├── dqn_lunarlander_demo.py
│   ├── a2c_cartpole_demo.py
│   └── a2c_lunarlander_demo.py
│
├── demonstrations/               # Original PPO demo scripts
│   ├── cartpole_demo.py
│   └── lunar_lander_demo.py
│
├── experiments/                  # Experimental results
│   ├── results_summary.csv       # Quantitative comparison table
│   ├── all_results.json          # Full numerical results
│   └── plots/
│       ├── results_*.png         # PPO modification training curves
│       ├── *_cartpole_results.png # Baseline algorithm curves (CartPole)
│       └── *_lunarlander_results.png # Baseline algorithm curves (LunarLander)
│
├── reports/                     # Written reports
│   ├── experiment_report.md      # Internal experiment log
│   └── final_report.md          # Academic paper-style report
│
├── requirements.txt
├── README.md
└── train.py
```

---

## ⚙️ Installation

### 1. Clone and navigate to the project

```bash
cd ~/Desktop/PPO_main
```

### 2. Create and activate a conda environment

```bash
conda create -n ppo python=3.10 -y
conda activate ppo
```

### 3. Install dependencies

```bash
pip install -r requirements.txt
```

Or directly via conda run:

```bash
conda run -n ppo pip install -r requirements.txt
```

---

## 🚀 How to Run

All scripts should be run from the `PPO_main/` directory:

```bash
conda run -n ppo python <script.py>
```

### Running PPO Baselines

```bash
# CartPole-v1
conda run -n ppo python demonstrations/cartpole_demo.py

# LunarLander-v3
conda run -n ppo python demonstrations/lunar_lander_demo.py
```

### Running PPO Improvements

```bash
# Gradient Accumulation (best on LunarLander)
conda run -n ppo python ppo/improvements/ppo_gradient_accumulation.py

# Adaptive Epsilon
conda run -n ppo python ppo/improvements/ppo_adaptive_epsilon.py

# Value Clipping
conda run -n ppo python ppo/improvements/ppo_value_clip.py

# Larger Network
conda run -n ppo python ppo/improvements/ppo_larger_network.py

# No Entropy Bonus
conda run -n ppo python ppo/improvements/ppo_no_entropy.py

# Higher Learning Rate
conda run -n ppo python ppo/improvements/ppo_higher_lr.py
```

### Running Baseline Algorithms

```bash
# REINFORCE
conda run -n ppo python baseline/reinforce_cartpole_demo.py
conda run -n ppo python baseline/reinforce_lunarlander_demo.py

# DQN
conda run -n ppo python baseline/dqn_cartpole_demo.py
conda run -n ppo python baseline/dqn_lunarlander_demo.py

# A2C
conda run -n ppo python baseline/a2c_cartpole_demo.py
conda run -n ppo python baseline/a2c_lunarlander_demo.py

# Random
conda run -n ppo python baseline/random_cartpole_demo.py
conda run -n ppo python baseline/random_lunarlander_demo.py
```

---

## 📊 Key Results

### PPO Modifications Comparison

| Method | CartPole-v1 (Final) | LunarLander-v3 (Final) | Notes |
|--------|---------------------|------------------------|-------|
| **PPO Baseline** | 471.10 | 158.27 | Reference |
| **+ Gradient Accumulation** | 463.65 | **173.19** 🏆 | Best on LunarLander (+9.4%) |
| **+ Higher LR (1e-3)** | **475.56** 🏆 | 92.92 | Best on CartPole |
| + Adaptive Epsilon | 443.62 | −15.90 | Unstable on LunarLander |
| + Larger Network | 333.86 | 128.20 | Overfitting risk |
| + Value Clipping | 369.38 | 35.95 | Over-constrains critic |
| + No Entropy | 369.27 | 79.00 | Critical for exploration |
| + Reward Scaling | 9.36 ❌ | N/A | Complete failure |

### Algorithm Comparison

| Algorithm | CartPole-v1 (Final) | LunarLander-v3 (Final) | Assessment |
|-----------|---------------------|------------------------|------------|
| **PPO** | **449.19** | **117.06** | ✅ Best overall |
| REINFORCE | 480.83 | 66.14 | Good on simple tasks |
| DQN | 115.82 | 61.28 | Sub-optimal, needs tuning |
| A2C | 16.40 ❌ | −592.41 ❌ | Did not converge |
| Random | 21.40 | −180.03 | Baseline reference |

**Key Finding:** PPO is the most robust algorithm across both simple and complex tasks. Gradient accumulation (+9.4% on LunarLander) is the best modification for complex environments.

---

## 🔬 Methodology

### PPO Objective (Schulman et al., 2017)

$$\mathcal{L}^{\text{CLIP}}(\theta) = \mathbb{E}_t \left[ \min\left(r_t(\theta) \hat{A}_t,\ \text{clip}(r_t(\theta), 1 - \epsilon, 1 + \epsilon) \hat{A}_t\right) \right]$$

where $r_t(\theta) = \frac{\pi_\theta(a_t|s_t)}{\pi_{\theta_{\text{old}}}(a_t|s_t)}$ and $\hat{A}_t$ is the GAE($\lambda$) advantage estimate.

### Default Hyperparameters

| Parameter | Value |
|-----------|-------|
| Learning rate | $3 \times 10^{-4}$ |
| Discount ($\gamma$) | 0.99 |
| GAE lambda ($\lambda$) | 0.95 |
| Clipping epsilon ($\epsilon$) | 0.2 |
| Value coefficient ($c_1$) | 0.5 |
| Entropy coefficient ($c_2$) | 0.01 |
| Batch size | 64 |
| Epochs per update | 10 |
| Max gradient norm | 0.5 |

---

## 📁 Output Files

- **`experiments/results_summary.csv`** — CSV table of all results
- **`experiments/all_results.json`** — JSON with full numerical data
- **`experiments/plots/*.png`** — Training curves for all methods
- **`reports/final_report.md`** — Academic paper-style report
- **`reports/experiment_report.md`** — Internal experiment log

---

## 📚 References

- Schulman, J., Wolski, F., Dhariwal, P., Radford, A., & Klimov, O. (2017). *Proximal Policy Optimization Algorithms.* arXiv:1707.06347
- Schulman, J., Moritz, P., Levine, S., Jordan, M., & Abbeel, P. (2015). *High-Dimensional Continuous Control Using Generalized Advantage Estimation.* arXiv:1506.02438
- Mnih, V., et al. (2015). *Human-level control through deep reinforcement learning.* Nature
- Mnih, V., et al. (2016). *Asynchronous Methods for Deep Reinforcement Learning.* ICML
- Gymnasium Documentation: https://gymnasium.farama.org/

---

## 📄 License

MIT License — see `LICENSE` file for details.
