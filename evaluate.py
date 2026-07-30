import gymnasium as gym
import flappy_bird_gymnasium
import torch
import numpy as np
from dqn import DQN

def evaluate(model_path, num_episodes=50, device="cpu"):
    env = gym.make("FlappyBird-v0", render_mode=None)
    num_states = env.observation_space.shape[0]
    num_actions = env.action_space.n

    policy_dqn = DQN(num_states, num_actions).to(device)
    policy_dqn.load_state_dict(torch.load(model_path, map_location=device))
    policy_dqn.eval()

    pipes_cleared = []

    for ep in range(num_episodes):
        state, _ = env.reset()
        state = torch.tensor(state, dtype=torch.float, device=device)
        done = False
        pipes = 0

        while not done:
            with torch.no_grad():
                action = policy_dqn(state.unsqueeze(0)).squeeze().argmax()
            next_state, reward, terminated, truncated, _ = env.step(action.item())
            done = terminated or truncated
            if reward >= 1.0:   # env gives +1.0 for a pipe pass
                pipes += 1
            state = torch.tensor(next_state, dtype=torch.float, device=device)

        pipes_cleared.append(pipes)
        print(f"Episode {ep+1}: {pipes} pipes")

    pipes_cleared = np.array(pipes_cleared)
    print("\n--- Evaluation Summary ---")
    print(f"Mean:   {pipes_cleared.mean():.2f}")
    print(f"Median: {np.median(pipes_cleared):.2f}")
    print(f"Std:    {pipes_cleared.std():.2f}")
    print(f"Min/Max: {pipes_cleared.min()} / {pipes_cleared.max()}")

if __name__ == "__main__":
    evaluate("runs/FlappyBird-v0.pt", num_episodes=50)