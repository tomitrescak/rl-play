#!/usr/bin/env python3
"""
Test script for pygame visualization.
Demonstrates the animated visualization of a trained DDQN agent.
"""

import os
import sys

# Add the project root to the path
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from ddqn import DDQNAlgorithm, TrainingRoutine
from environments import create_environment

def test_visualization():
    """Test the pygame visualization with a simple custom environment."""
    print("Testing pygame visualization...")
    
    # Create a custom GridWorld environment
    env = create_environment("custom")
    
    # Create DDQN algorithm
    algorithm = DDQNAlgorithm(
        environment=env,
        hidden_layers=[64, 32],
        learning_rate=1e-3,
        epsilon_start=1.0,
        epsilon_end=0.01,
        epsilon_decay=0.99,
        target_update_frequency=50,
        batch_size=16
    )
    
    print(f"Created algorithm for {env.name}")
    print(f"Grid size: {env.grid_size}x{env.grid_size}")
    print(f"Start: {env.start_pos}, Goal: {env.goal_pos}")
    print(f"Obstacles: {env.obstacles}")
    
    # Create training routine
    training = TrainingRoutine(
        algorithm=algorithm,
        max_episodes=100,
        evaluation_frequency=50,
        save_frequency=200,  # Don't save during quick test
        log_frequency=25
    )
    
    # Quick training
    print("\nQuick training for demonstration...")
    results = training.train()
    
    print(f"\nTraining completed!")
    print(f"Final evaluation reward: {results['final_evaluation_reward']:.2f}")
    
    # Test pygame visualization
    print("\nStarting pygame visualization...")
    print("This will show the trained agent in an animated window.")
    
    try:
        viz_results = training.visualize_trained_agent(
            num_episodes=3,
            fps=5  # Slower for better observation
        )
        print("Visualization completed successfully!")
        return True
    except Exception as e:
        print(f"Visualization failed: {e}")
        print("Falling back to text-based test...")
        training.test(num_episodes=3, render=True)
        return False

if __name__ == "__main__":
    print("="*60)
    print("DDQN Pygame Visualization Test")
    print("="*60)
    
    success = test_visualization()
    
    if success:
        print("\n✅ Pygame visualization test completed successfully!")
    else:
        print("\n⚠️ Pygame visualization test failed, but fallback worked.")
    
    print("\nTo manually test visualization:")
    print("1. Train a model: python main.py train --env custom --episodes 100 --visualize-after-training")
    print("2. Or visualize existing model: python main.py visualize --model <path> --env custom --episodes 5")
