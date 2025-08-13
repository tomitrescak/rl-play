#!/usr/bin/env python3
"""
DDQN (Double Deep Q-Network) Implementation for Learning

This is a streamlined version of the DDQN implementation designed for training an agent in a simple grid world environment.

Author: DDQN Learning Implementation
Date: August 2025
"""

import numpy as np
import pygame
import tensorflow as tf
from tensorflow import keras
import random
import sys
import argparse
from collections import deque
import time
import threading
import os
import traceback
import copy
from typing import Callable, Dict, Any, List, Optional, Tuple

# Import DDQN components
from ddqn import DDQNAgent, Network

# Import SimpleGridWorld environment
from ddqn.environment import Environment
from environments.simple_grid_world import SimpleGridWorld
from environments.gym_environment import GymEnvironment

def create_environment(env_name: str = "simple_grid_world"):
    """
    Create an environment by name.
    
    Args:
        env_name (str): Name of the environment to create.
                       If "simple_grid_world", creates the custom grid world.
                       Otherwise, creates a gymnasium environment with that name.
    
    Returns:
        Environment: The created environment instance
    """
    if env_name == "simple_grid_world":
        # Return a factory function for simple grid world (ignoring extra parameters)
        def simple_grid_factory(is_demo: bool = False, render_mode=None):
            return SimpleGridWorld()
        return simple_grid_factory
    else:
        # Return a factory function for gymnasium environments
        def gym_env_factory(is_demo: bool = False, render_mode=None):
            return GymEnvironment(env_name, is_demo=is_demo, render_mode=render_mode)
        return gym_env_factory

# Import live visualizer
from visualization.live_visualizer import LiveTrainingVisualizer
from visualization.live_plots import LivePlots

# Import console dashboard
from utils import init_dashboard, startup_message, training_stats, episode_message, start_dashboard, stop_dashboard, run_dashboard_with_worker

# Suppress TensorFlow warnings for cleaner output
import os

from visualization.static_visualizer import visualize_loaded_model
os.environ['TF_CPP_MIN_LOG_LEVEL'] = '2'
# Additional TensorFlow configuration to reduce warnings
os.environ['TF_ENABLE_ONEDNN_OPTS'] = '0'
tf.get_logger().setLevel('ERROR')

# Configure TensorFlow for cleaner execution
tf.config.experimental.enable_tensor_float_32_execution(False)  # Disable TF32 for reproducibility
# Enable eager execution to avoid graph mode complications
tf.config.run_functions_eagerly(True)

# Simple GPU configuration for faster training
def configure_simple_gpu():
    """Configure GPU for optimal performance in simple learning scenarios."""
    # Set TensorFlow threading for better performance
    tf.config.threading.set_inter_op_parallelism_threads(0)
    tf.config.threading.set_intra_op_parallelism_threads(0)
    
    gpus = tf.config.experimental.list_physical_devices('GPU')
    if gpus:
        try:
            # Enable memory growth to avoid allocation issues
            for gpu in gpus:
                tf.config.experimental.set_memory_growth(gpu, True)
            
            # Set GPU as preferred device
            tf.config.experimental.set_visible_devices(gpus[0], 'GPU')
            
            # Disable XLA JIT compilation to reduce warnings
            tf.config.optimizer.set_jit(False)
            
            startup_message(f"🚀 GPU configured: {gpus[0].name}")
            return True
        except RuntimeError as e:
            startup_message(f"⚠️ GPU configuration failed: {e}")
        startup_message("👾 GPU detected")
    else:
        startup_message("💻 No GPU detected, using CPU")
    return False

# Configure GPU at startup
GPU_ENABLED = configure_simple_gpu()

class Visualiser:
    """Base class for visualizers."""
    
    def __init__(self):
        # 2) Init your pygame window (any size you like)
        pygame.init()
        self.W = 900
        self.H = 600
        self.clock = pygame.time.Clock()
        self.screen = pygame.display.set_mode((self.W, self.H))
    
    def render(self, frame, reward, env):
        # convert ndarray -> pygame.Surface
        # make_surface expects (W, H, 3) so swap axes
        surf = pygame.surfarray.make_surface(np.transpose(frame, (1, 0, 2)))

        # optionally scale to fit a region in your UI
        preview_w = int(self.W * 0.6)
        preview_h = int(self.H * 0.8)
        surf = pygame.transform.smoothscale(surf, (preview_w, preview_h))

        # --- draw your own UI ---
        self.screen.fill((20, 20, 20))
        self.screen.blit(surf, (20, 20))  # place the env preview

        # simple text HUD
        font = pygame.font.SysFont(None, 24)
        hud = font.render(f"reward: {reward:.3f}", True, (200, 200, 200))
        self.screen.blit(hud, (20, 20 + preview_h + 10))

        pygame.display.flip()

        # respect env's suggested FPS if available; else choose one
        fps = env.env.metadata.get("render_fps", 30)
        self.clock.tick(fps)


def train_ddqn_agent(episodes=500, render_frequency=1, enable_parallel_demo=True, enable_live_plots=True, 
                     save_frequency=50, save_name="ddqn_model", env_factory:Callable[[], Environment]|None=None) -> Tuple[DDQNAgent, List[float], List[float], Optional[LivePlots]]:
    """
    Train a DDQN agent on the specified environment with optional parallel demonstration and live plots.
    
    Args:
        episodes (int): Maximum number of episodes to train for
        render_frequency (int): How often to render the environment
        enable_parallel_demo (bool): Whether to run parallel demonstrations during training
        enable_live_plots (bool): Whether to show live training plots (only in background demo thread)
        save_frequency (int): How often to save the model (every N episodes, 0 to disable)
        save_name (str): Base name for saved model files
        env_factory (callable): Factory function to create environment instances
        
    Returns:
        Tuple of (agent, training_scores, training_losses)
    """
    startup_message("🚀 Starting DDQN Training!")
    startup_message(f"📊 Max Episodes: {episodes}")
    startup_message(f"🎬 Parallel Demo: {'Enabled' if enable_parallel_demo else 'Disabled'}")
    startup_message(f"📈 Live Plots: {'Enabled in background demo' if enable_live_plots and enable_parallel_demo else 'Disabled'}")
    startup_message(f"💾 Model Saving: {'Every ' + str(save_frequency) + ' episodes' if save_frequency > 0 else 'Disabled'}")
    if save_frequency > 0:
        startup_message(f"📁 Save Name: {save_name}")
    startup_message("="*30)

    # Create environment and agent
    
    train_env: Environment = env_factory(is_demo=False, render_mode="rgb_array")
    human_env = env_factory(is_demo=True, render_mode="rgb_array")  # For rendering in parallel demo

    # Get environment attributes with fallbacks for gymnasium environments
    target_success_rate = getattr(train_env, 'target_success_rate', 0.95)  # Default target success rate
    max_episode_steps = getattr(train_env, 'max_steps', 50)  # Default max steps
    state_shape = train_env.observation_space_shape  # New hybrid format: dict with 'grid' and 'vector' shapes
    
    # Calculate epsilon decay to reach 0.05 after 80% of episodes
    episodes_to_decay = int(episodes * 0.8)
    epsilon_decay = (0.05 / 1.0) ** (1 / episodes_to_decay)  # From 1.0 to 0.05 in 80% episodes
    
    agent = DDQNAgent(
        state_size=state_shape, 
        action_size=train_env.action_space_size,  # Use dynamic action space size
        learning_rate=0.003, 
        environment=train_env,
        use_gpu=GPU_ENABLED,
        epsilon_decay=epsilon_decay,
        batch_size=32
    )
    
    # Training tracking
    scores = []
    losses = []
    running_score = 0
    total_steps = 0
    successful_episodes = np.zeros(50).tolist()
    
    # Setup for parallel demonstration and live plots
    demo_thread = None
    live_plots: LivePlots | None = None

    # Initialize live plots if enabled
    if enable_live_plots:
        try:
            live_plots = LivePlots(max_points=500)
            startup_message("📈 Live plots started in separate process!")
        except Exception as e:
            startup_message(f"⚠️ Could not start live plots: {e}")
            live_plots = None

    if enable_parallel_demo:
        # Shared references for the demo thread
        agent_ref = {'agent': agent, 'episode': 0}
        training_status = {'running': True, 'successful_episodes': successful_episodes}
        
        # Create pygame-based visualizer for demonstrations (separate from live plots)
        try:
            visualizer = LiveTrainingVisualizer(
                num_graphs=4, 
                grid_size=getattr(train_env, 'size', 10),
            )
            visualizer.start_async_demo_thread(
                lambda: env_factory(is_demo=True), agent_ref, training_status, None  # No training data for demo
            )
            startup_message("🎬 Live visualization with async demonstration started!")
        except Exception as e:
            startup_message(f"⚠️ Could not start live visualization: {e}")

    def save():
        try:
            # Create saves directory if it doesn't exist
            save_dir = "saves"
            os.makedirs(save_dir, exist_ok=True)
            
            # Save the final model
            agent.save_model(f"saves/{save_name}")
            startup_message(f"💾 Final model saved: {save_name}")
            
            
        except Exception as e:
            startup_message(f"⚠️ Failed to save final model: {e}")
    
    vis = Visualiser()

    # Training loop with multiple stopping conditions
    start_time = time.time()
    for episode in range(1, episodes + 1):
        episode_start = time.time()
        total_reward = 0
        episode_steps = 0
        episode_losses = []

        render_this_episode = (episode % render_frequency == 0)
        env = human_env if render_this_episode else train_env
        state = env.reset()
        
        # Track action counts for entropy per-episode
        action_counts: Dict[int, int] = {0: 0, 1: 0, 2: 0, 3: 0}
        
        # Episode loop (normal training without visualization)

        found_target = False

        while True:
            # Agent selects action
            action = agent.act(state, training=True)
            action_counts[action] = action_counts.get(action, 0) + 1
            
            # Environment responds
            next_state, reward, done, info = env.step(action)
            
            # Store experience
            agent.remember(state, action, reward, next_state, done)
            
            # Update tracking variables
            state = next_state
            total_reward += reward
            episode_steps += 1
            total_steps += 1
            
            # Train the agent
            loss = agent.replay()
            if loss is not None:
                losses.append(loss)
                episode_losses.append(loss)
            
            # Check if episode is done
            found_target = info.get("success", False)

            if render_this_episode:
                frame = env.render(mode="rgb_array")
                vis.render(frame, total_reward, env)

            if done:
                break
            
            # Prevent infinite episodes - use the max_episode_steps we determined earlier
            if episode_steps > max_episode_steps:
                episode_message(f"⚠️  Episode {episode} exceeded max steps, ending early.")
                break
        
        # Track performance
        scores.append(total_reward)
        running_score = 0.9 * running_score + 0.1 * total_reward  # Exponential moving average
        
        # Track successful episodes with rolling window of 50
        result = 1 if found_target else 0
        if len(successful_episodes) >= 50:
            successful_episodes.append(result)  # Remove oldest episode
        else:
            successful_episodes[episode - 1] = result

        # Adaptive epsilon update (replaces unconditional on-success decay)
        agent.update_epsilon_adaptive(episode_reward=total_reward, action_counts=action_counts, success=found_target)
        
        # Update live plots (if enabled)
        if enable_live_plots and live_plots:
            avg_loss = np.mean(episode_losses) if episode_losses else 0
            live_plots.update(
                episode=episode,
                reward=total_reward,
                loss=avg_loss,
                epsilon=agent.epsilon,
                steps=episode_steps
            )
        
        # Update references for parallel demonstration
        if enable_parallel_demo:
            agent_ref['episode'] = episode
            training_status['successful_episodes'] = successful_episodes

        # Progress reporting and demonstration
        episode_time = time.time() - episode_start
        total_time = time.time() - start_time
        
        # Gather extra metrics
        metrics = agent.get_training_metrics()
        
        # Update training statistics
        training_stats({
            "Episode": f"{episode}/{episodes}",
            "Total Steps": total_steps,
            "Episode Score": total_reward,
            "Episode Steps": episode_steps,
            "Episode Time": f"{episode_time:.1f}s",
            "Total Time": f"{total_time:.1f}s",
            "Running Average": f"{running_score:.2f}",
            "Epsilon": metrics['epsilon'],
            "Buffer Size": len(agent.replay_buffer),
            "Buffer Utilization": f"{metrics['buffer_utilization']*100:.1f}%",
            "TD Error Mean": metrics['td_error_mean'],
            "TD Error Std": metrics['td_error_std'],
            "Reward EMA": metrics['reward_ema'],
            "Action Entropy": metrics['action_entropy'],
            "Successful Episodes": f"{np.sum(successful_episodes):.0f}",
            "Last 50 Episodes": f"{np.sum(successful_episodes[-50:]):.0f} / 50 ({np.mean(successful_episodes[-50:]) * 100:.1f}%)",
            "Last 20 Episodes": f"{np.sum(successful_episodes[-20:]):.0f} / 20 ({np.mean(successful_episodes[-20:]) * 100:.1f}%)",
            "Loss": np.mean(losses[-20:]) if losses else "N/A"
        })
        
        # Periodic model saving
        if save_frequency > 0 and episode > 1 and episode % save_frequency == 0:
            save()
        
        # Early stopping condition (less aggressive)
        # Stop if agent consistently solves the environment for past 50 episodes
        if episode > 100 and np.mean(successful_episodes[-50:]) > target_success_rate:
            episode_message(f"🎯 Stopping: Agent consistently solving environment!")
            episode_message(f"   Success rate: {np.mean(successful_episodes[-50:]) / 50 * 100:.1f}%")
            break
    
    startup_message("-"*50)
    startup_message("🎉 Training completed!")
    startup_message(f"📊 Total Episodes: {episode + 1}")
    startup_message(f"⏱️  Total Steps: {total_steps}")
    startup_message(f"🏆 Last 50 Success Rate: {np.mean(successful_episodes[-50:]) / 50 * 100:.1f}%")
    startup_message(f"🏆 Last 20 Success Rate: {np.mean(successful_episodes[-20:]) / 20 * 100:.1f}%")
    
    # Final model save
    if save_frequency > 0:
       startup_message(f"💾 Saving Final Model")
       save()
    
    # Clean up live plots
    if live_plots:
        live_plots.close()
    
    return agent, scores, losses, live_plots



def show_device_info():
    """Display current device configuration."""
    startup_message("🖥️ Device Information:")
    startup_message(f"   TensorFlow version: {tf.__version__}")
    startup_message(f"   GPU available: {len(tf.config.list_physical_devices('GPU')) > 0}")
    startup_message(f"   Current device: {tf.config.list_logical_devices()}")
    if GPU_ENABLED:
        gpu_details = tf.config.experimental.list_physical_devices('GPU')
        for i, gpu in enumerate(gpu_details):
            details = tf.config.experimental.get_device_details(gpu)
            name = details.get('device_name', 'Unknown GPU')
            startup_message(f"   GPU {i}: {name}")


def main():
    """
    Main function demonstrating the complete DDQN learning process with parallel demonstrations.
    
    This function shows the entire workflow:
    1. Create and train a DDQN agent with parallel live demonstrations
    2. Visualize continuous agent performance during training
    3. Show final training results and statistics
    """
    # Initialize console dashboard
    init_dashboard()
    
    # Parse command-line arguments
    parser = argparse.ArgumentParser(description='Train a DDQN agent on SimpleGridWorld or visualize a trained model')
    parser.add_argument('--episodes', type=int, default=200, 
                       help='Maximum number of episodes to train (default: 30)')
    parser.add_argument('--save-frequency', type=int, default=50, 
                       help='Save model every N episodes (0 to disable, default: 50)')
    parser.add_argument('--save-name', type=str, default='ddqn_model', 
                       help='Base name for saved model files (default: ddqn_model)')
    parser.add_argument('--render-frequency', type=int, default=2,
                       help='Show progress every N episodes (default: 10)')
    parser.add_argument('--disable-demo', action='store_true', default=True,
                       help='Disable parallel demonstration during training')
    parser.add_argument('--disable-plots', action='store_true', default=True,
                       help='Disable live plots during training')
    parser.add_argument('--load-model', type=str, default=False,
                       help='Load a trained model from the specified path and only visualize (no training)')
    parser.add_argument('--no-dashboard', action='store_true',
                       help='Disable console dashboard (use regular console output)')
    parser.add_argument('--debug-port', type=int, default=0,
                       help='Port for the debugger to listen on (default: 5688)')
    parser.add_argument('--env', type=str, default='simple_grid_world',
                       help='Environment name (simple_grid_world for custom grid, or any gymnasium environment name)')

    args = parser.parse_args()
    
    # If we only want to visualize a saved model
    if args.load_model:
        visualize_loaded_model(args.load_model)
        return

    # Dashboard-enabled path: run the training worker while Textual runs on main thread

    result: Dict[str, Any] = {}
    
    def worker():
        # These messages will appear in the dashboard
        show_device_info()
        startup_message("🎓 Welcome to Simple DDQN Learning!")
        startup_message("This implementation demonstrates key Deep RL concepts:")
        startup_message("• Deep Q-Networks for value function approximation")
        startup_message("• Double DQN to reduce overestimation bias")
        startup_message("• Experience Replay for stable learning")
        startup_message("• Target Networks for stable training")
        startup_message("• Epsilon-Greedy exploration strategy")
        startup_message("• Boundary-aware action selection")
        startup_message("• Visit tracking with penalty system")
        startup_message("• 📈 NEW: Live training visualization with real-time plots!")
        startup_message("• 🎬 Parallel live demonstrations during training!")
        startup_message("="*30)
        
        try:
            startup_message("⏳ Training will stop automatically when:")
            startup_message(f"  • Maximum episodes reached ({args.episodes})")
            startup_message("  • Agent consistently solves the environment (90% success)")
            startup_message("  • Expected time: 2-5 minutes")
            startup_message("  • 📈 LIVE PLOTS: Real-time training visualization!")
            startup_message("  • 📊 See environment, episode info, and training metrics live!")
            startup_message(f"🎮 Environment: {args.env}")
            startup_message("🚀 Starting training with live visualization...")
            
            # Create environment factory
            env_factory = create_environment(args.env)
            
            agent, scores, losses, live_plots = train_ddqn_agent(
                episodes=args.episodes,
                render_frequency=args.render_frequency,
                enable_parallel_demo=not args.disable_demo,
                enable_live_plots=not args.disable_plots,
                save_frequency=args.save_frequency,
                save_name=args.save_name,
                env_factory=env_factory,
            )
            result['agent'] = agent
            result['scores'] = scores
            result['losses'] = losses

            print("\n📚 Learning Summary:")
            avg_score = np.mean(scores[-10:]) if len(scores) >= 10 else (np.mean(scores) if scores else 0)
            if avg_score > 5:
                startup_message("✅ The agent learned to navigate from start to goal!")
            else:
                startup_message("🔄 The agent is still learning - try running again or increase training time")

        except KeyboardInterrupt:
            episode_message("⏹️ Training interrupted by user")
            # Make sure to clean up live plots if interrupted
            if 'live_plots' in locals() and live_plots:
                live_plots.close()
        except Exception as e:
            episode_message(f"❌ An error occurred: {e}")
            traceback.print_exc()
            # Make sure to clean up live plots if there's an error
            if 'live_plots' in locals() and live_plots:
                live_plots.close()
            # Re-raise to ensure the dashboard exits and we handle later if needed
            raise

    if args.debug_port > 0:
        # Start the worker in a separate thread for debugging
        import debugpy
        print("Waiting for debugger attach...")
        debugpy.listen(("localhost", args.debug_port))  # Change port if needed
        debugpy.wait_for_client() 
        print("Debugger attached!")

    # Run dashboard + worker; dashboard closes automatically when worker finishes
    run_dashboard_with_worker(worker)
    
    if args.save_name:
        print("-"*50)
        print(f"▶️  LOAD WITH: python simple_ddqn_learning.py --load-model saves/{args.save_name}")
    else:
        print("❌ Model saving disabled (use --save-name <name> and --save-frequency <N> to enable)")

if __name__ == "__main__":
    main()



