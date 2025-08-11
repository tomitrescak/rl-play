#!/usr/bin/env python3
"""
Simplified DDQN (Double Deep Q-Network) Implementation for Learning

This is a streamlined version of the DDQN implementation designed for educational purposes.
It focuses on the core concepts of Deep Reinforcement Learning while removing advanced
features to make the code easier to understand and learn from.

Key Learning Concepts Covered:
1. Deep Q-Networks (DQN) - Using neural networks to approximate Q-values
2. Double DQN - Using two networks to reduce overestimation bias
3. Experience Replay - Storing and replaying past experiences for     # Parse command-line arguments
    parser = argparse.ArgumentParser(description='Train a DDQN agent on SimpleGridWorld')
    parser.add_argument('--episodes', type=int, default=30, 
                       help='Maximum number of episodes to train (default: 600)')
    parser.add_argument('--save-frequency', type=int, default=50, 
                       help='Save model every N episodes (0 to disable, default: 50)')
    parser.add_argument('--save-name', type=str, default='ddqn_model', 
                       help='Base name for saved model files (default: ddqn_model)')
    parser.add_argument('--render-frequency', type=int, default=10,
                       help='Show progress every N episodes (default: 10)')
    parser.add_argument('--disable-demo', action='store_true',
                       help='Disable parallel demonstration during training')
    parser.add_argument('--disable-plots', action='store_true',
                       help='Disable live plots during training')
    parser.add_argument('--load-model', type=str, default=None,
                       help='Load a trained model from path and visualize execution only (skips training)')rget Networks - Using a separate network f        # Train the agent with reasonable limits
        print("⏳ Training will stop automatically when:")
        print(f"  • Maximum episodes reached ({args.episodes})")
        print("  • Agent consistently solves the environment (80% success)")
        print("  • Expected time: 2-5 minutes")
        print("  • 📈 LIVE PLOTS: Real-time training visualization with interactive plots!")
        print("  • 📊 See environment, episode info, and training metrics live!")
        print("\n🚀 Starting training with live visualization...")e target computation
5. Epsilon-Greedy Exploration - Balancing exploration vs exploitation
6. Soft Target Updates (Tau) - Smoothly updating target network weights
7. Training Frequency - Controlling computational efficiency by training every N steps

Author: DDQN Learning Implementation
Date: August 2025
"""

import numpy as np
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
from typing import Dict, Any, List, Optional, Tuple

# Import DDQN components
from ddqn import SimpleDDQNAgent, Network

# Import SimpleGridWorld environment
from environments.simple_grid_world import SimpleGridWorld

# Import live visualizer
from visualization.live_visualizer import LiveTrainingVisualizer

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


def train_ddqn_agent(episodes=500, render_frequency=1, enable_parallel_demo=True, enable_live_plots=True, 
                     save_frequency=50, save_name="ddqn_model") -> Tuple[SimpleDDQNAgent, List[float], List[float], Optional[LiveTrainingVisualizer]]:
    """
    Train a DDQN agent on the SimpleGridWorld environment with optional parallel demonstration and live plots.
    
    Args:
        episodes (int): Maximum number of episodes to train for
        render_frequency (int): How often to render the environment
        enable_parallel_demo (bool): Whether to run parallel demonstrations during training
        enable_live_plots (bool): Whether to show live training plots (only in background demo thread)
        save_frequency (int): How often to save the model (every N episodes, 0 to disable)
        save_name (str): Base name for saved model files
        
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
    env = SimpleGridWorld()
    state_size = 12  # New state: 2 (agent pos) + 2 (goal pos) + 8 (surrounding obs)
    agent = SimpleDDQNAgent(
        state_size=state_size, 
        action_size=4, 
        learning_rate=0.003, 
        grid_size=env.size,
        environment=env,
        use_gpu=GPU_ENABLED
    )
    
    # Training tracking
    scores = []
    losses = []
    running_score = 0
    total_steps = 0
    successful_episodes = np.zeros(50).tolist()
    
    # Plot data for sharing with background demo (if enabled)
    plot_data = {'scores': [], 'losses': [], 'epsilon': [], 'steps': []}
    
    # Setup for parallel demonstration
    demo_thread = None
    visualizer: LiveTrainingVisualizer | None = None

    if enable_parallel_demo:
        # Shared references for the demo thread
        agent_ref = {'agent': agent, 'episode': 0}
        training_status = {'running': True, 'successful_episodes': successful_episodes}
        
        # Share training data for live demo plots (only if live plots enabled)
        training_data_ref = plot_data if enable_live_plots else None
        
        # Create visualizer and start the continuous parallel demonstration thread
        if enable_live_plots and training_data_ref:
            try:
                # Create a demo environment to get the render function
                
                visualizer = LiveTrainingVisualizer(
                    num_graphs=4, 
                    grid_size=env.size,
                )
                visualizer.start_async_demo_thread(
                    lambda: SimpleGridWorld(name="[Demo] "), agent_ref, training_status, training_data_ref
                )
                startup_message("🎬 Live visualization with async demonstration started!")
            except Exception as e:
                startup_message(f"⚠️ Could not start live visualization: {e}")
                visualizer = None
        else:
            startup_message("📈 Live plots disabled or no training data provided")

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
    
    # Training loop with multiple stopping conditions
    start_time = time.time()
    for episode in range(1, episodes + 1):
        episode_start = time.time()
        state = env.reset()
        total_reward = 0
        episode_steps = 0
        episode_losses = []
        
        # Episode loop (normal training without visualization)

        found_target = False

        while True:
            # Agent selects action
            action = agent.act(state, training=True)
            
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

            if done:
                break
            
            # Prevent infinite episodes - in a 5x5 grid, max should be ~15 steps
            if episode_steps > 15:
                episode_message(f"⚠️  Episode {episode} exceeded max steps, ending early.")
                break
        
        # Track performance
        scores.append(total_reward)
        running_score = 0.9 * running_score + 0.1 * total_reward  # Exponential moving average
        
        # Count successful episodes and update epsilon only on success

        # Track successful episodes with rolling window of 50
        result = 1 if found_target else 0
        if len(successful_episodes) >= 50:
            successful_episodes.append(result)  # Remove oldest episode
        else:
            successful_episodes[episode - 1] = result


        agent.update_epsilon_on_success()
        
        # Update shared plot data for background demo (if enabled)
        if enable_parallel_demo and enable_live_plots:
            avg_loss = np.mean(episode_losses) if episode_losses else 0
            plot_data['scores'].append(total_reward)
            plot_data['losses'].append(avg_loss)
            plot_data['epsilon'].append(agent.epsilon)
            plot_data['steps'].append(episode_steps)
            
            # Limit history length for performance
            max_history = 200
            for key in plot_data:
                if len(plot_data[key]) > max_history:
                    plot_data[key] = plot_data[key][-max_history:]
        
        # Update references for parallel demonstration
        if enable_parallel_demo:
            agent_ref['episode'] = episode
            training_status['successful_episodes'] = successful_episodes

        # Progress reporting and demonstration
        # if episode % render_frequency == 0 or episode < 10:
        episode_time = time.time() - episode_start
        total_time = time.time() - start_time
        
        # Update training statistics
        training_stats({
            "Episode": f"{episode}/{episodes}",
            "Total Steps": total_steps,
            "Episode Score": total_reward,
            "Episode Steps": episode_steps,
            "Episode Time": f"{episode_time:.1f}s",
            "Total Time": f"{total_time:.1f}s",
            "Running Average": f"{running_score:.2f}",
            "Epsilon": agent.epsilon,
            "Buffer Size": len(agent.replay_buffer),
            "Successful Episodes": f"{np.sum(successful_episodes):.0f}",
            "Last 50 Episodes": f"{np.sum(successful_episodes[-50:]):.0f} / 50 ({np.mean(successful_episodes[-50:]) * 100:.1f}%)",
            "Last 20 Episodes": f"{np.sum(successful_episodes[-20:]):.0f} / 20 ({np.mean(successful_episodes[-20:]) * 100:.1f}%)",
            "Loss": np.mean(losses[-20:]) if losses else "N/A"
        })
        
        # Episode message
        # episode_message(f"📊 Episode {episode}/{episodes} (Step {total_steps})")
        # episode_message(f"💰 Score: {total_reward:.2f} (in {episode_steps} steps)")
        # episode_message(f"📈 Running Average: {running_score:.2f}")
        # episode_message(f"🎲 Epsilon: {agent.epsilon:.3f}")
        # if losses:
        #     episode_message(f"📉 Recent Loss: {np.mean(losses[-20:]):.4f}")
        
        # Periodic model saving
        if save_frequency > 0 and episode > 1 and episode % save_frequency == 0:
            save()
        
        # Early stopping condition (less aggressive)
        # Stop if agent consistently solves the environment for past 50 episodes
        if episode > 100 and np.mean(successful_episodes[-50:]) > 0.8:
            episode_message(f"🎯 Stopping: Agent consistently solving environment!")
            episode_message(f"   Success rate: {np.mean(successful_episodes[-50:]) / 50 * 100:.1f}%")
            break
    
    # Stop parallel demonstration thread if running
    # if enable_parallel_demo and demo_thread and visualizer:
    #     visualizer._running = False
    #     startup_message("🎬 Stopping parallel demonstration...")
    #     # training_status['running'] = False

    #     demo_thread.join(timeout=5.0)  # Wait up to 5 seconds for thread to finish
    #     # visualizer.close()
    #     startup_message("🎬 Parallel demonstration stopped.")
    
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
    
    return agent, scores, losses, visualizer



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
    parser.add_argument('--render-frequency', type=int, default=10,
                       help='Show progress every N episodes (default: 10)')
    parser.add_argument('--disable-demo', action='store_true', default=False,
                       help='Disable parallel demonstration during training')
    parser.add_argument('--disable-plots', action='store_true', default=False,
                       help='Disable live plots during training')
    parser.add_argument('--load-model', type=str, default=None,
                       help='Load a trained model from the specified path and only visualize (no training)')
    parser.add_argument('--no-dashboard', action='store_true',
                       help='Disable console dashboard (use regular console output)')
    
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
            startup_message("  • Agent consistently solves the environment (80% success)")
            startup_message("  • Expected time: 2-5 minutes")
            startup_message("  • 📈 LIVE PLOTS: Real-time training visualization!")
            startup_message("  • 📊 See environment, episode info, and training metrics live!")
            startup_message("🚀 Starting training with live visualization...")
            
            agent, scores, losses, visualizer = train_ddqn_agent(
                episodes=args.episodes,
                render_frequency=args.render_frequency,
                enable_parallel_demo=not args.disable_demo,
                enable_live_plots=not args.disable_plots,
                save_frequency=args.save_frequency,
                save_name=args.save_name,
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

            # if visualizer:
            #     visualizer.stop()
            #     startup_message("🎬 Live visualization stopped.")

        except KeyboardInterrupt:
            episode_message("⏹️ Training interrupted by user")
        except Exception as e:
            episode_message(f"❌ An error occurred: {e}")
            traceback.print_exc()
            # Re-raise to ensure the dashboard exits and we handle later if needed
            raise

    # Run dashboard + worker; dashboard closes automatically when worker finishes
    run_dashboard_with_worker(worker)
    
    if args.save_name:
        print("-"*50)
        print(f"▶️  LOAD WITH: python simple_ddqn_learning.py --load-model saves/{args.save_name}")
    else:
        print("❌ Model saving disabled (use --save-name <name> and --save-frequency <N> to enable)")

if __name__ == "__main__":
    main()



