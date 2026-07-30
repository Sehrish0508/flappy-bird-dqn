import os
os.environ["SDL_VIDEODRIVER"] = "dummy"  # prevent a real game window from popping up

import gradio as gr
import gymnasium as gym
import flappy_bird_gymnasium
import torch
import numpy as np
import imageio
from dqn import DQN

# The 'spaces' package is only meaningful on Hugging Face Spaces (ZeroGPU hardware).
# Fall back to a no-op decorator when running locally/elsewhere so this file works everywhere.
try:
    import spaces
    gpu_decorator = spaces.GPU(duration=30)
except ImportError:
    def gpu_decorator(func):
        return func

MODEL_PATH = "runs/best-model-FlappyBird-v0.pt"
device = "cpu"  # Spaces free tier is CPU-only, and this network is tiny anyway

# Load model once at startup (not on every click) for speed
_env_probe = gym.make("FlappyBird-v0", render_mode=None)
NUM_STATES = _env_probe.observation_space.shape[0]
NUM_ACTIONS = _env_probe.action_space.n
_env_probe.close()

policy_dqn = DQN(NUM_STATES, NUM_ACTIONS).to(device)
policy_dqn.load_state_dict(torch.load(MODEL_PATH, map_location=device))
policy_dqn.eval()


@gpu_decorator
def play_episode():
    """Run one greedy episode, capture frames, return a video file + pipe count."""
    env = gym.make("FlappyBird-v0", render_mode="rgb_array")
    state, _ = env.reset()
    state = torch.tensor(state, dtype=torch.float, device=device)

    frames = []
    pipes = 0
    done = False

    while not done:
        frame = env.render()
        frames.append(frame)

        with torch.no_grad():
            action = policy_dqn(state.unsqueeze(0)).squeeze().argmax()

        next_state, reward, terminated, truncated, _ = env.step(action.item())
        done = terminated or truncated

        if reward >= 1.0:
            pipes += 1

        state = torch.tensor(next_state, dtype=torch.float, device=device)

    env.close()

    # Save frames as a browser-compatible mp4 video
    video_path = "episode.mp4"
    imageio.mimsave(video_path, frames, fps=30, macro_block_size=1, codec="libx264")

    return video_path, f"Pipes cleared: {pipes}"


CUSTOM_CSS = """
@import url('https://fonts.googleapis.com/css2?family=Press+Start+2P&family=Nunito:wght@400;600;800&display=swap');

.gradio-container {
    background: linear-gradient(180deg, #4EC0CA 0%, #7FD8E0 55%, #9FE6AE 100%) !important;
    font-family: 'Nunito', sans-serif !important;
}

#title-block {
    text-align: center;
    padding: 28px 16px 8px 16px;
}

#title-block h1 {
    font-family: 'Press Start 2P', monospace !important;
    font-size: 28px !important;
    color: #2B2118 !important;
    text-shadow: 3px 3px 0px #FFD447;
    letter-spacing: 1px;
    margin-bottom: 14px !important;
}

#title-block p {
    font-family: 'Nunito', sans-serif !important;
    font-size: 16px !important;
    color: #23414A !important;
    max-width: 560px;
    margin: 0 auto !important;
    font-weight: 600;
}

#play-btn {
    font-family: 'Press Start 2P', monospace !important;
    font-size: 14px !important;
    background: #73BF2E !important;
    color: #ffffff !important;
    border: none !important;
    border-bottom: 6px solid #4E8A1D !important;
    border-radius: 14px !important;
    padding: 18px 10px !important;
    box-shadow: 0 6px 0 rgba(0,0,0,0.08);
    transition: transform 0.08s ease, border-bottom-width 0.08s ease;
}

#play-btn:hover {
    transform: translateY(2px);
    border-bottom-width: 4px !important;
}

#video-card {
    background: #FFF8E7;
    border: 4px solid #2B2118;
    border-radius: 18px;
    padding: 14px;
    box-shadow: 6px 6px 0px rgba(43,33,24,0.15);
}

#score-box textarea {
    font-family: 'Press Start 2P', monospace !important;
    font-size: 15px !important;
    text-align: center !important;
    background: #FFD447 !important;
    border: 3px solid #2B2118 !important;
    border-radius: 10px !important;
    color: #2B2118 !important;
    padding: 14px !important;
}
"""

with gr.Blocks(title="Flappy Bird DQN Agent", css=CUSTOM_CSS) as demo:
    with gr.Column(elem_id="title-block"):
        gr.Markdown(
            """
            # FLAPPY BIRD // DQN
            A Deep Q-Network agent, trained from scratch with PyTorch, playing Flappy Bird.
            Every run is a fresh, randomly generated course — scores naturally vary episode to episode.
            """
        )
    with gr.Row():
        with gr.Column(scale=1, min_width=200):
            play_btn = gr.Button("▶ PLAY EPISODE", elem_id="play-btn")
            score_output = gr.Textbox(label="", elem_id="score-box", interactive=False, show_label=False)
        with gr.Column(scale=2):
            with gr.Column(elem_id="video-card"):
                video_output = gr.Video(label="Agent Gameplay", autoplay=True, height=500, show_label=False)

    play_btn.click(fn=play_episode, outputs=[video_output, score_output])

if __name__ == "__main__":
    demo.launch()
