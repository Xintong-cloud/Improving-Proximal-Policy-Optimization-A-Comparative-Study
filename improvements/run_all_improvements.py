"""
Unified runner for all PPO improvements.
Tests each improvement on both CartPole and LunarLander environments.
Outputs results to the improvements/ directory.
"""
import sys
import os
import subprocess
import json
import time

# All improvements and their configurations
IMPROVEMENTS = {
    "1_larger_network": {
        "module": "ppo_larger_network",
        "description": "Larger Network (hidden=256)",
        "expected_better": True,
        "reason": "More capacity to learn complex policies"
    },
    "2_adaptive_epsilon": {
        "module": "ppo_adaptive_epsilon", 
        "description": "Adaptive Epsilon Clipping",
        "expected_better": True,
        "reason": "Self-tuning clipping range prevents under/over-updating"
    },
    "3_value_clip": {
        "module": "ppo_value_clip",
        "description": "Separate Value Network + Value Clipping",
        "expected_better": True,
        "reason": "Prevents catastrophic value function updates"
    },
    "4_reward_scaling": {
        "module": "ppo_reward_scaling",
        "description": "Reward Normalization",
        "expected_better": True,
        "reason": "More stable learning across varying reward scales"
    },
    "5_no_entropy": {
        "module": "ppo_no_entropy",
        "description": "No Entropy Bonus",
        "expected_better": False,
        "reason": "Baseline comparison - tests if entropy is needed"
    },
    "6_gradient_accumulation": {
        "module": "ppo_gradient_accumulation",
        "description": "Gradient Accumulation + More Epochs",
        "expected_better": True,
        "reason": "More policy updates per sample for better sample efficiency"
    },
    "7_higher_lr": {
        "module": "ppo_higher_lr",
        "description": "Higher Learning Rate (1e-3)",
        "expected_better": False,
        "reason": "Often causes instability, used as a negative baseline"
    },
}

def get_cartpole_script(imp_module):
    return f'''
import sys, os
sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import gymnasium as gym
import torch
import numpy as np
from tqdm import tqdm
from {imp_module} import PPO
import matplotlib.pyplot as plt

env = gym.make("CartPole-v1")
state_dim = env.observation_space.shape[0]
action_dim = env.action_space.n

ppo = PPO(state_dim, action_dim)
episode_rewards = []
avg_rewards = []

for episode in tqdm(range(500), desc="{imp_module}"):
    state, _ = env.reset()
    states, actions, log_probs, rewards, dones = [], [], [], [], []
    
    for _ in range(500):
        state_tensor = torch.tensor(state, dtype=torch.float32, device=ppo.device)
        action, log_prob, _ = ppo.actor_critic.get_action(state_tensor)
        discrete_action = action.item()
        next_state, reward, terminated, truncated, _ = env.step(discrete_action)
        done = terminated or truncated
        
        states.append(state)
        actions.append(discrete_action)
        log_probs.append(log_prob.item())
        rewards.append(reward)
        dones.append(done)
        
        state = next_state
        if done:
            break
    
    ppo.update(states, actions, log_probs, rewards, dones, next_state)
    episode_rewards.append(sum(rewards))
    avg_rewards.append(np.mean(episode_rewards[-100:]))

env.close()

final_avg = avg_rewards[-1]
print(f"\\n[RESULT] CartPole Final Avg Reward: {{final_avg:.2f}}")
print(f"[RESULT] Best Avg Reward: {{max(avg_rewards):.2f}}")

# Save result
with open("improvements/results_{imp_module}_cartpole.json", "w") as f:
    json.dump({{"final_avg": final_avg, "best_avg": max(avg_rewards), "all_rewards": episode_rewards, "all_avg": avg_rewards}}, f)

# Save plot
plt.figure(figsize=(10, 5))
plt.plot(episode_rewards, alpha=0.3, label="Episode Reward")
plt.plot(avg_rewards, label="Avg Reward (100 eps)")
plt.xlabel("Episode")
plt.ylabel("Reward")
plt.title("{imp_module} - CartPole")
plt.legend()
plt.savefig(f"improvements/results_{imp_module}_cartpole.png")
plt.close()
'''

def get_lunar_lander_script(imp_module):
    return f'''
import sys, os
sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import gymnasium as gym
import torch
import numpy as np
from tqdm import tqdm
from {imp_module} import PPO
import matplotlib.pyplot as plt

env = gym.make("LunarLander-v3")
state_dim = env.observation_space.shape[0]
action_dim = env.action_space.n

ppo = PPO(state_dim, action_dim)
episode_rewards = []
avg_rewards = []
best_avg = -float("inf")

for episode in tqdm(range(1000), desc="{imp_module}"):
    state, _ = env.reset()
    states, actions, log_probs, rewards, dones = [], [], [], [], []
    
    for _ in range(1000):
        state_tensor = torch.FloatTensor(state)
        action, log_prob, _ = ppo.actor_critic.get_action(state_tensor)
        discrete_action = action.item()
        next_state, reward, done, truncated, _ = env.step(discrete_action)
        
        states.append(state)
        actions.append(discrete_action)
        log_probs.append(log_prob.item())
        rewards.append(reward)
        dones.append(done or truncated)
        
        state = next_state
        if done or truncated:
            break
    
    ppo.update(states, actions, log_probs, rewards, dones, next_state)
    episode_rewards.append(sum(rewards))
    avg_rewards.append(np.mean(episode_rewards[-100:]))
    
    if avg_rewards[-1] > best_avg and episode > 100:
        best_avg = avg_rewards[-1]

env.close()

final_avg = avg_rewards[-1]
print(f"\\n[RESULT] LunarLander Final Avg Reward: {{final_avg:.2f}}")
print(f"[RESULT] Best Avg Reward: {{best_avg:.2f}}")

# Save result
with open("improvements/results_{imp_module}_lunar.json", "w") as f:
    json.dump({{"final_avg": final_avg, "best_avg": best_avg, "all_rewards": episode_rewards, "all_avg": avg_rewards}}, f)

# Save plot
plt.figure(figsize=(10, 5))
plt.plot(episode_rewards, alpha=0.3, label="Episode Reward")
plt.plot(avg_rewards, label="Avg Reward (100 eps)")
plt.xlabel("Episode")
plt.ylabel("Reward")
plt.title("{imp_module} - LunarLander-v3")
plt.legend()
plt.savefig(f"improvements/results_{imp_module}_lunar.png")
plt.close()
'''

def main():
    results = {}
    
    print("=" * 70)
    print("PPO IMPROVEMENTS BENCHMARK")
    print("=" * 70)
    
    for key, info in IMPROVEMENTS.items():
        module = info["module"]
        print(f"\\n{'='*70}")
        print(f"Testing: {info['description']} ({module})")
        print(f"{'='*70}")
        
        os.makedirs("improvements", exist_ok=True)
        
        # Test CartPole
        print(f"\\n--- CartPole ---")
        cartpole_script = get_cartpole_script(module)
        script_path = f"improvements/_test_{module}_cartpole.py"
        with open(script_path, "w") as f:
            f.write("import json\n" + cartpole_script)
        
        result = subprocess.run(
            ["/Users/jixintong/miniconda3/bin/conda", "run", "-n", "ppo", "python", script_path],
            capture_output=True, text=True, cwd="/Users/jixintong/Desktop/PPO_main"
        )
        os.remove(script_path)
        
        cartpole_result = {"ran": False, "final_avg": None, "best_avg": None}
        if result.returncode == 0:
            print(result.stdout[-500:] if len(result.stdout) > 500 else result.stdout)
            json_path = f"/Users/jixintong/Desktop/PPO_main/improvements/results_{module}_cartpole.json"
            if os.path.exists(json_path):
                with open(json_path) as f:
                    cartpole_result = json.load(f)
                    cartpole_result["ran"] = True
        else:
            print("FAILED:")
            print(result.stderr[-1000:] if len(result.stderr) > 1000 else result.stderr)
        
        # Test LunarLander
        print(f"\\n--- LunarLander ---")
        lunar_script = get_lunar_lander_script(module)
        script_path = f"improvements/_test_{module}_lunar.py"
        with open(script_path, "w") as f:
            f.write("import json\n" + lunar_script)
        
        result = subprocess.run(
            ["/Users/jixintong/miniconda3/bin/conda", "run", "-n", "ppo", "python", script_path],
            capture_output=True, text=True, cwd="/Users/jixintong/Desktop/PPO_main"
        )
        os.remove(script_path)
        
        lunar_result = {"ran": False, "final_avg": None, "best_avg": None}
        if result.returncode == 0:
            print(result.stdout[-500:] if len(result.stdout) > 500 else result.stdout)
            json_path = f"/Users/jixintong/Desktop/PPO_main/improvements/results_{module}_lunar.json"
            if os.path.exists(json_path):
                with open(json_path) as f:
                    lunar_result = json.load(f)
                    lunar_result["ran"] = True
        else:
            print("FAILED:")
            print(result.stderr[-1000:] if len(result.stderr) > 1000 else result.stderr)
        
        results[key] = {
            "description": info["description"],
            "reason": info["reason"],
            "cartpole": cartpole_result,
            "lunar": lunar_result
        }
    
    # Save all results
    with open("/Users/jixintong/Desktop/PPO_main/improvements/all_results.json", "w") as f:
        json.dump(results, f, indent=2)
    
    print(f"\\n{'='*70}")
    print("SUMMARY")
    print(f"{'='*70}")
    
    # Reference values
    ref_cartpole = 471.10
    ref_lunar = 158.27
    
    for key, r in results.items():
        cp = r["cartpole"]["final_avg"]
        ll = r["lunar"]["final_avg"]
        cp_diff = f"+{cp - ref_cartpole:.1f}" if cp else "N/A"
        ll_diff = f"+{ll - ref_lunar:.1f}" if ll else "N/A"
        print(f"{r['description'][:35]:35s} | CP: {str(cp_diff):>8s} | LL: {str(ll_diff):>8s}")
    
    print(f"\\nReference: CartPole={ref_cartpole:.1f}, LunarLander={ref_lunar:.1f}")
    print(f"Results saved to: improvements/all_results.json")

if __name__ == "__main__":
    main()
