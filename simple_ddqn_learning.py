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
    parser.add_argument('--episodes', type=int, default=600, 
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
            
            print(f"🚀 GPU configured: {gpus[0].name}")
            return True
        except RuntimeError as e:
            print(f"⚠️  GPU configuration failed: {e}")
        print("👾 GPU detected")
    else:
        print("💻 No GPU detected, using CPU")
    return False

# Configure GPU at startup
GPU_ENABLED = configure_simple_gpu()


def train_ddqn_agent(episodes=500, render_frequency=20, enable_parallel_demo=True, enable_live_plots=True, 
                     save_frequency=50, save_name="ddqn_model"):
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
    print("🚀 Starting DDQN Training!")
    print(f"📊 Max Episodes: {episodes}")
    print(f"🎬 Parallel Demo: {'Enabled' if enable_parallel_demo else 'Disabled'}")
    print(f"📈 Live Plots: {'Enabled in background demo' if enable_live_plots and enable_parallel_demo else 'Disabled'}")
    print(f"💾 Model Saving: {'Every ' + str(save_frequency) + ' episodes' if save_frequency > 0 else 'Disabled'}")
    if save_frequency > 0:
        print(f"📁 Save Name: {save_name}")
    print("="*50)
    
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
    successful_episodes = 0
    
    # Plot data for sharing with background demo (if enabled)
    plot_data = {'scores': [], 'losses': [], 'epsilon': [], 'steps': []}
    
    # Setup for parallel demonstration
    demo_thread = None
    visualizer = None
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
                demo_thread = visualizer.start_async_demo_thread(
                    lambda: SimpleGridWorld(), agent_ref, training_status, training_data_ref
                )
                print("🎬 Live visualization with async demonstration started!")
            except Exception as e:
                print(f"⚠️ Could not start live visualization: {e}")
                visualizer = None
        else:
            print("📈 Live plots disabled or no training data provided")

    def save():
        try:
            # Create saves directory if it doesn't exist
            save_dir = "saves"
            os.makedirs(save_dir, exist_ok=True)
            
            # Save the final model
            agent.save_model(f"saves/{save_name}")
            print(f"💾 Final model saved: {save_name}")
            
            
        except Exception as e:
            print(f"⚠️ Failed to save final model: {e}")
    
    # Training loop with multiple stopping conditions
    start_time = time.time()
    for episode in range(episodes):
        episode_start = time.time()
        state = env.reset()
        total_reward = 0
        episode_steps = 0
        episode_losses = []
        
        # Episode loop (normal training without visualization)
        while True:
            # Agent selects action
            action = agent.act(state, training=True)
            
            # Environment responds
            next_state, reward, done, _ = env.step(action)
            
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
            if done:
                break
            
            # Prevent infinite episodes - in a 5x5 grid, max should be ~15 steps
            if episode_steps > 15:
                print(f"⚠️ Episode {episode} exceeded max steps, ending early.")
                break
        
        # Track performance
        scores.append(total_reward)
        running_score = 0.9 * running_score + 0.1 * total_reward  # Exponential moving average
        
        # Count successful episodes and update epsilon only on success
        if total_reward > 5:  # Goal gives +10, so >5 means likely reached goal
            successful_episodes += 1
        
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
        if episode % render_frequency == 0 or episode < 10:
            episode_time = time.time() - episode_start
            total_time = time.time() - start_time
            print(f"\n📊 Episode {episode}/{episodes} (Step {total_steps})")
            print(f"💰 Score: {total_reward:.2f} (in {episode_steps} steps)")
            print(f"⏱️  Episode time: {episode_time:.1f}s, Total time: {total_time:.1f}s")
            print(f"📈 Running Average: {running_score:.2f}")
            print(f"🎲 Epsilon: {agent.epsilon:.3f}")
            print(f"🧠 Buffer Size: {len(agent.replay_buffer)}")
            print(f"🏆 Successful Episodes: {successful_episodes}")
            if losses:
                print(f"📉 Recent Loss: {np.mean(losses[-20:]):.4f}")
        
        # Periodic model saving
        if save_frequency > 0 and episode > 0 and episode % save_frequency == 0:
            save()
        
        # Early stopping condition (less aggressive)
        # Stop if agent consistently solves the environment
        if episode > 100 and successful_episodes / (episode + 1) > 0.8:
            print(f"\n🎯 Stopping: Agent consistently solving environment!")
            print(f"   Success rate: {successful_episodes/(episode+1)*100:.1f}%")
            break
    
    # Stop parallel demonstration thread if running
    if enable_parallel_demo and demo_thread and visualizer:
        print("🎬 Stopping parallel demonstration...")
        training_status['running'] = False
        demo_thread.join(timeout=5.0)  # Wait up to 5 seconds for thread to finish
        visualizer.close()
        print("🎬 Parallel demonstration stopped.")
    
    print(f"\n🎉 Training completed!")
    print(f"📊 Total Episodes: {episode + 1}")
    print(f"⏱️  Total Steps: {total_steps}")
    print(f"🏆 Success Rate: {successful_episodes/(episode+1)*100:.1f}%")
    
    # Final model save
    if save_frequency > 0:
       save()
    
    # Close the training environment
    env.close()
    
    return agent, scores, losses



def show_device_info():
    """Display current device configuration."""
    print("\n🖥️  Device Information:")
    print(f"   TensorFlow version: {tf.__version__}")
    print(f"   GPU available: {len(tf.config.list_physical_devices('GPU')) > 0}")
    print(f"   Current device: {tf.config.list_logical_devices()}")
    if GPU_ENABLED:
        gpu_details = tf.config.experimental.list_physical_devices('GPU')
        for i, gpu in enumerate(gpu_details):
            details = tf.config.experimental.get_device_details(gpu)
            name = details.get('device_name', 'Unknown GPU')
            print(f"   GPU {i}: {name}")


def main():
    """
    Main function demonstrating the complete DDQN learning process with parallel demonstrations.
    
    This function shows the entire workflow:
    1. Create and train a DDQN agent with parallel live demonstrations
    2. Visualize continuous agent performance during training
    3. Show final training results and statistics
    """
    # Parse command-line arguments
    parser = argparse.ArgumentParser(description='Train a DDQN agent on SimpleGridWorld or visualize a trained model')
    parser.add_argument('--episodes', type=int, default=600, 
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
                       help='Load a trained model from the specified path and only visualize (no training)')
    
    args = parser.parse_args()
    
    # Show device information
    show_device_info()

    # Check if we should load a model and only visualize
    if args.load_model:
        visualize_loaded_model(args.load_model)
        return
    
    print("🎓 Welcome to Simple DDQN Learning!")
    print("This implementation demonstrates key Deep RL concepts:")
    print("• Deep Q-Networks for value function approximation")
    print("• Double DQN to reduce overestimation bias")
    print("• Experience Replay for stable learning")
    print("• Target Networks for stable training")
    print("• Epsilon-Greedy exploration strategy")
    print("• Boundary-aware action selection")
    print("• Visit tracking with penalty system")
    print("• � NEW: Live training visualization with real-time plots!")
    print("• 🎬 Parallel live demonstrations during training!")
    print("\n" + "="*60)
    
    try:
        # Train the agent with reasonable limits
        print("⏳ Training will stop automatically when:")
        print("  • Maximum episodes reached (600)")
        print("  • Agent consistently solves the environment (80% success)")
        print("  • Expected time: 2-5 minutes")
        print("  • � LIVE PLOTS: Real-time training visualization with interactive plots!")
        print("  • 📊 See environment, episode info, and training metrics live!")
        print("\n🚀 Starting training with live visualization...")
        
        agent, scores, losses = train_ddqn_agent(
            episodes=args.episodes,                      # Use command-line argument
            render_frequency=args.render_frequency,      # Use command-line argument
            enable_parallel_demo=not args.disable_demo,  # Use command-line argument
            enable_live_plots=not args.disable_plots,    # Use command-line argument
            save_frequency=args.save_frequency,           # Use command-line argument
            save_name=args.save_name                      # Use command-line argument
        )
        
        # Final demonstration using the new synchronous visualizer method
        print("\n🧪 Final demonstration of trained agent...")
        env = SimpleGridWorld()
        successful_episodes = sum(1 for score in scores if score > 5)
        
        # Run final demo using the synchronous visualizer method
        print("🎮 Running final demo with synchronous visualizer...")
        try:
            # Prepare final training data
            final_training_data = {
                'scores': scores.copy(),
                'losses': losses.copy(),
                'epsilon': [agent.epsilon] * len(scores),
                'steps': list(range(len(scores)))
            }
            
            # Create demo environment and visualizer for final demo
            final_visualizer = LiveTrainingVisualizer(
                num_graphs=4, 
                grid_size=env.size
            )
            
            # Run synchronous demo (will wait for user to close window)
            final_visualizer.run_sync_demo(
                env,
                agent,
                final_training_data, 
                len(scores)
            )
            
            print("✅ Final demonstration completed!")
            
        except Exception as e:
            print(f"⚠️ Could not run final demo with visualizer: {e}")
            print("🎮 Running text-only final demo...")
            # Fallback to simple text demo
            try:
                state = env.reset()
                total_reward = 0
                demo_steps = 0
                actions_names = ['Up', 'Right', 'Down', 'Left']
                
                while demo_steps < 15:
                    action = agent.act(state, training=False)
                    state, reward, done, _ = env.step(action)
                    total_reward += reward
                    demo_steps += 1
                    print(f"Step {demo_steps}: {actions_names[action]} -> Reward: {reward:.1f}")
                    if done:
                        break
                
                success = total_reward > 5
                print(f"📊 Final Demo Result: {total_reward:.2f} in {demo_steps} steps - {'✅ SUCCESS' if success else '❌ FAILED'}")
            except Exception as fallback_e:
                print(f"⚠️ Even text demo failed: {fallback_e}")
        
        try:
            env.close()
        except Exception as e:
            print(f"⚠️ Error closing environment: {e}")
        
        # Training results visualization
        print("\n📊 Training results were shown live during parallel demonstrations")
        
        # Provide learning insights
        print("\n📚 Learning Summary:")
        avg_score = np.mean(scores[-10:]) if len(scores) >= 10 else np.mean(scores)
        if avg_score > 5:
            print("✅ The agent learned to navigate from start to goal!")
        else:
            print("🔄 The agent is still learning - try running again or increase training time")
        
        print("• Experience replay helped stabilize learning")
        print("• Epsilon-greedy balanced exploration vs exploitation")
        print("• Double DQN reduced overestimation of Q-values")
        print("• Target network provided stable learning targets")
        print("• Soft updates (tau) smoothly transferred knowledge to target network")
        print("• Training frequency reduced computational cost by training every few steps")
        print("• 🎬 Continuous parallel demonstrations showed real-time policy improvements")
        
        print("\n🎯 Try experimenting with:")
        print("• Use --episodes N to train for N episodes")
        print("• Use --save-frequency N to save model every N episodes")
        print("• Use --save-name NAME to change model save name")
        print("• Use --load-model PATH to load and visualize a trained model (no training)")
        print("• Use --disable-demo to turn off parallel demonstrations")
        print("• Use --disable-plots to turn off live plots")
        print("• Different learning rates in SimpleDDQNAgent")
        print("• Different network architectures in the shared Network class")
        print("• Different exploration strategies (epsilon parameters)")
        print("• Different tau values for soft updates (0.001 to 0.01)")
        print("• Different training frequencies (1 to 10 steps)")
        print("• Different reward structures in SimpleGridWorld")
        
        print("\n💾 Model Saving & Loading:")
        if args.save_frequency > 0:
            print(f"• Models saved every {args.save_frequency} episodes in 'saves/' directory")
            print(f"• Base save name: '{args.save_name}'")
            print("• Final model automatically saved at end of training")
        else:
            print("• Model saving disabled (use --save-frequency N to enable)")
        print("• Use --load-model PATH to load and visualize any saved model")
        print("• Example: python simple_ddqn_learning.py --load-model ddqn_model")
        print("• Note: Models saved with older versions may not be compatible due to Lambda layer changes")
        print("  If you get Lambda layer errors, retrain and save a new model with the current version")
        
    except KeyboardInterrupt:
        print("\n\n⏹️  Training interrupted by user")
        print("Training data was captured and visualized during the session.")
        
    except Exception as e:
        print(f"\n❌ An error occurred: {e}")
        print("This might be due to missing dependencies or other issues.")
        print("Check the error details below for troubleshooting.")
        import traceback
        traceback.print_exc()


if __name__ == "__main__":
    main()



