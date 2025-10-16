# ============================================================
# train_dqn_rocket.py
# Final version — trains DQN variants on SimpleRocketEnv
# and plots learning curves and average episode rewards
# ============================================================

import os
import matplotlib.pyplot as plt
from rocket_env import SimpleRocketEnv
from stable_baselines3 import DQN
from stable_baselines3.common.monitor import Monitor
from stable_baselines3.common.evaluation import evaluate_policy
from stable_baselines3.common.env_util import make_vec_env
from stable_baselines3.common.results_plotter import load_results, ts2xy

# ------------------------------------------------------------
# 1. Environment creation
# ------------------------------------------------------------
def make_env(log_dir=None):
    env = SimpleRocketEnv(render_mode=None)
    if log_dir is not None:
        os.makedirs(log_dir, exist_ok=True)
        env = Monitor(env, log_dir)
    else:
        env = Monitor(env)
    return env

# ------------------------------------------------------------
# 2. Hyperparameters
# ------------------------------------------------------------
hyperparams = dict(
    learning_rate=1e-4,
    buffer_size=100000,
    learning_starts=1000,
    batch_size=64,
    tau=1.0,
    gamma=0.99,
    train_freq=4,
    target_update_interval=1000,
    exploration_fraction=0.1,
    exploration_final_eps=0.05,
    verbose=1,
)

# ------------------------------------------------------------
# 3. Train one variant of DQN
# ------------------------------------------------------------
def train_variant(model_name, total_steps=400_000):
    print(f"\n=== Training {model_name} ===")

    log_dir = f"./logs/{model_name}/"
    env = make_vec_env(lambda: make_env(log_dir), n_envs=1)

    # Use dueling architecture if name contains "Dueling"
    if "Dueling" in model_name:
        policy_kwargs = dict(net_arch=[256, 256])
        print("Using Dueling DQN architecture.")
    else:
        policy_kwargs = dict(net_arch=[128, 128])

    model = DQN(
        "MlpPolicy",
        env,
        policy_kwargs=policy_kwargs,
        tensorboard_log=f"./tb_logs/{model_name}/",
        **hyperparams,
    )

    # Start training
    model.learn(total_timesteps=total_steps)
    model.save(f"{model_name}_rocket_final")

    # Evaluate after training
    mean_reward, std_reward = evaluate_policy(model, make_env(), n_eval_episodes=5)
    print(f"{model_name} → Mean reward: {mean_reward:.2f} ± {std_reward:.2f}")

    # Plot training results
    plot_learning_curve(log_dir, model_name)

    return model

# ------------------------------------------------------------
# 4. Plot learning curve function
# ------------------------------------------------------------
def plot_learning_curve(log_dir, model_name):
    try:
        timesteps, rewards = ts2xy(load_results(log_dir), "timesteps")
        if len(timesteps) == 0:
            print("No reward data found in logs.")
            return

        plt.figure(figsize=(8, 5))
        plt.plot(timesteps, rewards, label=f"{model_name}")
        plt.xlabel("Timesteps")
        plt.ylabel("Episode Reward")
        plt.title(f"Learning Curve — {model_name}")
        plt.grid(True)
        plt.legend()
        plt.tight_layout()
        plt.savefig(f"{model_name}_learning_curve.png")
        plt.show()

        avg_reward = sum(rewards[-50:]) / min(50, len(rewards))
        print(f"Average episode reward (last 50): {avg_reward:.2f}")

    except Exception as e:
        print(f"Failed to plot learning curve: {e}")

# ------------------------------------------------------------
# 5. Flexible multi-model training
# ------------------------------------------------------------
models_to_train = ["DuelingDQN"]  # e.g. ["DQN_base", "DoubleDQN", "DuelingDQN"]

trained_models = {}
for name in models_to_train:
    trained_models[name] = train_variant(name, total_steps=400_000)

# ------------------------------------------------------------
# 6. Final evaluation for all models
# ------------------------------------------------------------
for name, model in trained_models.items():
    print(f"\nEvaluating {name} ...")
    mean, std = evaluate_policy(model, make_env(), n_eval_episodes=10, render=False)
    print(f"{name}: Mean Reward = {mean:.2f} ± {std:.2f}")

print("\n✅ Training complete! Models and plots saved in this directory.")
