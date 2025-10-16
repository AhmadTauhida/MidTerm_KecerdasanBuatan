# ============================================================
# run_trained_model.py
# Runs trained DQN models on SimpleRocketEnv for 10 episodes
# and plots the episode rewards as learning curves
# ============================================================

import time
import matplotlib.pyplot as plt
from stable_baselines3 import DQN
from sb3_contrib import QRDQN
from rocket_env import SimpleRocketEnv

# ------------------------------------------------------------
# 1. Configuration
# ------------------------------------------------------------
MODEL_NAMES = ["DQN_base", "DoubleDQN", "DuelingDQN"]  # List of models to evaluate
N_EPISODES = 10

# ------------------------------------------------------------
# 2. Load environment
# ------------------------------------------------------------
def make_env():
    return SimpleRocketEnv(render_mode="human")

# ------------------------------------------------------------
# 3. Load model (with fallback logic)
# ------------------------------------------------------------
def load_model(model_name, model_path, env):
    try:
        if model_name == "DuelingDQN":
            model = QRDQN.load(model_path, env=env)
        else:
            model = DQN.load(model_path, env=env)
        print(f"✅ Loaded model: {model_name} from {model_path}")
        return model
    except AttributeError as e:
        print(f"⚠️ Error loading {model_name} with QRDQN: {e}")
        print("🔁 Falling back to DQN.load()")
        model = DQN.load(model_path, env=env)
        return model

# ------------------------------------------------------------
# 4. Run model and collect rewards
# ------------------------------------------------------------
def run_and_collect_rewards(model, env, n_episodes=10):
    rewards_per_episode = []

    for ep in range(1, n_episodes + 1):
        obs, _ = env.reset()
        done, truncated = False, False
        total_reward = 0
        print(f"\n=== Episode {ep}/{n_episodes} ===")

        while not (done or truncated):
            action, _ = model.predict(obs, deterministic=True)
            obs, reward, done, truncated, info = env.step(action)
            total_reward += reward
            env.render()
            time.sleep(0.02)

        rewards_per_episode.append(total_reward)
        print(f"🎯 Episode {ep} Reward: {total_reward:.2f}")

    env.close()
    return rewards_per_episode

# ------------------------------------------------------------
# 5. Plot learning curve and return average reward
# ------------------------------------------------------------
def plot_learning_curve(rewards, model_name):
    plt.figure(figsize=(8, 5))
    plt.plot(range(1, len(rewards) + 1), rewards, marker='o', color='steelblue')
    plt.xlabel("Episode")
    plt.ylabel("Total Reward")
    plt.title(f"{model_name} — Evaluation over {len(rewards)} Episodes")
    plt.grid(True)
    plt.tight_layout()
    plt.savefig(f"{model_name}_evaluation_curve.png")
    plt.show()

    avg_reward = sum(rewards) / len(rewards)
    return avg_reward

# ------------------------------------------------------------
# 6. Main
# ------------------------------------------------------------
if __name__ == "__main__":
    for model_name in MODEL_NAMES:
        print(f"\n==============================")
        print(f" Evaluating model: {model_name}")
        print(f"==============================")

        env = make_env()
        model_path = f"./{model_name}_rocket_final.zip"
        model = load_model(model_name, model_path, env)
        rewards = run_and_collect_rewards(model, env, n_episodes=N_EPISODES)
        avg_reward = plot_learning_curve(rewards, model_name)
        print(f"\n📊 {model_name} — Average reward over {N_EPISODES} episodes: {avg_reward:.2f}")

    print("\n✅ All evaluations complete. Curves saved as PNGs.")
