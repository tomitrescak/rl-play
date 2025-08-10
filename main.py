#!/usr/bin/env python3
"""
DDQN (Double Deep Q-Network) Main Script

This script provides a command-line interface for training and testing DDQN agents
on various environments. It supports different environment types and provides
comprehensive configuration options.

Usage:
    python main.py train --env CartPole-v1 --episodes 1000
    python main.py test --env CartPole-v1 --model path/to/model
    python main.py --help

Author: DDQN Implementation
"""

import argparse
import json
import numpy as np
import sys
import os
import time
from pathlib import Path
from typing import Dict, Any, Optional

# Configure TensorFlow logging to reduce warnings
os.environ['TF_CPP_MIN_LOG_LEVEL'] = '2'  # 0 = all logs, 1 = filter INFO, 2 = filter WARNING, 3 = filter ERROR
import warnings
warnings.filterwarnings('ignore', category=FutureWarning)
warnings.filterwarnings('ignore', category=UserWarning)

# Import DDQN components
from ddqn import (
    DDQNAlgorithm, 
    TrainingRoutine, 
    Visualization,
    Environment
)

# Import environment implementations (these will be created later)
from environments import create_environment


def parse_arguments():
    """Parse command line arguments."""
    parser = argparse.ArgumentParser(
        description="DDQN Reinforcement Learning Framework",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
Examples:
  # Train on CartPole
  python main.py train --env CartPole-v1 --episodes 1000 --lr 1e-3

  # Train with custom parameters and pygame visualization
  python main.py train --env custom --episodes 500 --visualize-after-training --visualization-episodes 3

  # Test trained model
  python main.py test --env CartPole-v1 --model models/cartpole_best --episodes 10

  # Visualize training results (static plots)
  python main.py visualize --results results/training_metrics.json

  # Visualize trained agent behavior (animated)
  python main.py visualize --model models/custom_best --env custom --episodes 5 --fps 8

  # Hyperparameter sweep
  python main.py sweep --env CartPole-v1 --param learning_rate --values 1e-4,1e-3,1e-2
        """
    )
    
    subparsers = parser.add_subparsers(dest='command', help='Available commands')
    
    # Train command
    train_parser = subparsers.add_parser('train', help='Train a DDQN agent')
    add_training_arguments(train_parser)
    
    # Test command
    test_parser = subparsers.add_parser('test', help='Test a trained agent')
    add_testing_arguments(test_parser)
    
    # Visualize command
    viz_parser = subparsers.add_parser('visualize', help='Visualize training results')
    add_visualization_arguments(viz_parser)
    
    # Hyperparameter sweep command
    sweep_parser = subparsers.add_parser('sweep', help='Perform hyperparameter sweep')
    add_sweep_arguments(sweep_parser)
    
    return parser.parse_args()


def add_training_arguments(parser):
    """Add training-specific arguments."""
    # Environment
    parser.add_argument('--env', type=str, required=True, 
                       help='Environment name (e.g., CartPole-v1, LunarLander-v2)')
    
    # Training parameters
    parser.add_argument('--episodes', type=int, default=1000,
                       help='Number of training episodes (default: 1000)')
    parser.add_argument('--max-steps', type=int, default=1000,
                       help='Maximum steps per episode (default: 1000)')
    parser.add_argument('--target-reward', type=float, default=None,
                       help='Target average reward for early stopping')
    
    # Network parameters
    parser.add_argument('--network-type', type=str, default='dense',
                       choices=['dense', 'cnn', 'hybrid'],
                       help='Neural network type (default: dense)')
    parser.add_argument('--hidden-layers', type=str, default='512,256',
                       help='Hidden layer sizes, comma-separated (default: 512,256)')
    parser.add_argument('--lr', '--learning-rate', type=float, default=1e-3,
                       help='Learning rate (default: 1e-3)')
    parser.add_argument('--dueling', action='store_true', default=True,
                       help='Use dueling architecture (default: True)')
    
    # DDQN parameters
    parser.add_argument('--gamma', type=float, default=0.99,
                       help='Discount factor (default: 0.99)')
    parser.add_argument('--epsilon-start', type=float, default=1.0,
                       help='Initial epsilon (default: 1.0)')
    parser.add_argument('--epsilon-end', type=float, default=0.01,
                       help='Final epsilon (default: 0.01)')
    parser.add_argument('--epsilon-decay', type=float, default=0.995,
                       help='Epsilon decay rate (default: 0.995)')
    parser.add_argument('--tau', type=float, default=0.005,
                       help='Soft update parameter (default: 0.005)')
    
    # Replay buffer parameters
    parser.add_argument('--buffer-size', type=int, default=100000,
                       help='Replay buffer size (default: 100000)')
    parser.add_argument('--batch-size', type=int, default=32,
                       help='Training batch size (default: 32)')
    parser.add_argument('--prioritized-replay', action='store_true',
                       help='Use prioritized experience replay')
    
    # Training schedule
    parser.add_argument('--train-frequency', type=int, default=4,
                       help='Training frequency in steps (default: 4)')
    parser.add_argument('--target-update-frequency', type=int, default=100,
                       help='Target network update frequency (default: 100)')
    parser.add_argument('--warm-up-steps', type=int, default=1000,
                       help='Warm-up steps before training (default: 1000)')
    
    # Output and logging
    parser.add_argument('--output-dir', type=str, default='results',
                       help='Output directory (default: results)')
    parser.add_argument('--model-name', type=str, default=None,
                       help='Model name (default: env_name_timestamp)')
    parser.add_argument('--save-frequency', type=int, default=100,
                       help='Model save frequency in episodes (default: 100)')
    parser.add_argument('--log-frequency', type=int, default=10,
                       help='Log frequency in episodes (default: 10)')
    
    # Evaluation
    parser.add_argument('--eval-frequency', type=int, default=100,
                       help='Evaluation frequency in episodes (default: 100)')
    parser.add_argument('--eval-episodes', type=int, default=10,
                       help='Number of evaluation episodes (default: 10)')
    
    # Other options
    parser.add_argument('--seed', type=int, default=None,
                       help='Random seed for reproducibility')
    parser.add_argument('--render', action='store_true',
                       help='Render environment during training')
    parser.add_argument('--config', type=str, default=None,
                       help='Configuration file (JSON format)')
    parser.add_argument('--no-gpu', action='store_true',
                       help='Disable GPU usage (use CPU only)')
    parser.add_argument('--gpu-memory-limit', type=int, default=None,
                       help='Limit GPU memory usage (MB)')
    parser.add_argument('--mixed-precision', action='store_true', default=True,
                       help='Use mixed precision training (default: True)')
    parser.add_argument('--visualize-after-training', action='store_true',
                       help='Show pygame visualization after training (for custom environments)')
    parser.add_argument('--visualization-episodes', type=int, default=5,
                       help='Number of episodes to visualize (default: 5)')
    parser.add_argument('--visualization-fps', type=int, default=10,
                       help='Visualization frames per second (default: 10)')


def add_testing_arguments(parser):
    """Add testing-specific arguments."""
    parser.add_argument('--env', type=str, required=True,
                       help='Environment name')
    parser.add_argument('--model', type=str, required=True,
                       help='Path to trained model')
    parser.add_argument('--episodes', type=int, default=10,
                       help='Number of test episodes (default: 10)')
    parser.add_argument('--render', action='store_true', default=True,
                       help='Render environment during testing (default: True)')
    parser.add_argument('--output-dir', type=str, default='test_results',
                       help='Output directory for test results (default: test_results)')
    parser.add_argument('--seed', type=int, default=None,
                       help='Random seed for reproducibility')


def add_visualization_arguments(parser):
    """Add visualization-specific arguments."""
    parser.add_argument('--results', type=str, required=False,
                       help='Path to training results (JSON file)')
    parser.add_argument('--model', type=str, required=False,
                       help='Path to trained model for agent visualization')
    parser.add_argument('--env', type=str, required=False,
                       help='Environment name for agent visualization')
    parser.add_argument('--output-dir', type=str, default='plots',
                       help='Output directory for plots (default: plots)')
    parser.add_argument('--show', action='store_true',
                       help='Display plots interactively')
    parser.add_argument('--episodes', type=int, default=5,
                       help='Number of episodes to visualize agent (default: 5)')
    parser.add_argument('--fps', type=int, default=10,
                       help='Visualization frames per second (default: 10)')


def add_sweep_arguments(parser):
    """Add hyperparameter sweep arguments."""
    parser.add_argument('--env', type=str, required=True,
                       help='Environment name')
    parser.add_argument('--param', type=str, required=True,
                       help='Parameter to sweep')
    parser.add_argument('--values', type=str, required=True,
                       help='Parameter values, comma-separated')
    parser.add_argument('--episodes', type=int, default=500,
                       help='Episodes per sweep run (default: 500)')
    parser.add_argument('--output-dir', type=str, default='sweep_results',
                       help='Output directory for sweep results')


def load_config(config_path: str) -> Dict[str, Any]:
    """Load configuration from JSON file."""
    with open(config_path, 'r') as f:
        return json.load(f)


def save_results(results: Dict[str, Any], filepath: str):
    """Save results to JSON file."""
    # Convert numpy arrays to lists for JSON serialization
    def convert_numpy(obj):
        if isinstance(obj, np.ndarray):
            return obj.tolist()
        elif isinstance(obj, np.floating):
            return float(obj)
        elif isinstance(obj, np.integer):
            return int(obj)
        elif isinstance(obj, dict):
            return {k: convert_numpy(v) for k, v in obj.items()}
        elif isinstance(obj, list):
            return [convert_numpy(item) for item in obj]
        return obj
    
    results_converted = convert_numpy(results)
    
    with open(filepath, 'w') as f:
        json.dump(results_converted, f, indent=2)


def setup_directories(output_dir: str) -> Dict[str, str]:
    """Setup output directories."""
    base_path = Path(output_dir)
    directories = {
        'base': str(base_path),
        'models': str(base_path / 'models'),
        'plots': str(base_path / 'plots'),
        'logs': str(base_path / 'logs'),
        'results': str(base_path / 'results')
    }
    
    for path in directories.values():
        Path(path).mkdir(parents=True, exist_ok=True)
    
    return directories


def train_agent(args):
    """Train a DDQN agent."""
    print("Starting DDQN Training...")
    print(f"Environment: {args.env}")
    
    # Setup directories
    dirs = setup_directories(args.output_dir)
    
    # Set random seed
    if args.seed is not None:
        np.random.seed(args.seed)
        import random
        random.seed(args.seed)
        import tensorflow as tf
        tf.random.set_seed(args.seed)
    else:
        import tensorflow as tf
    
    # Configure TensorFlow to reduce verbose logging
    tf.get_logger().setLevel('ERROR')
    tf.autograph.set_verbosity(0)
    
    # Configure GPU settings
    use_gpu = not args.no_gpu
    if args.gpu_memory_limit:
        import tensorflow as tf
        gpus = tf.config.experimental.list_physical_devices('GPU')
        if gpus:
            try:
                tf.config.experimental.set_memory_limit(gpus[0], args.gpu_memory_limit)
                print(f"GPU memory limit set to {args.gpu_memory_limit} MB")
            except Exception as e:
                print(f"Could not set GPU memory limit: {e}")
    
    print(f"GPU usage: {'Enabled' if use_gpu else 'Disabled'}")
    
    # Load configuration if provided
    config = {}
    if args.config:
        config = load_config(args.config)
    
    # Create environment
    env = create_environment(args.env)
    
    # Parse hidden layers
    hidden_layers = [int(x.strip()) for x in args.hidden_layers.split(',')]
    
    # Create DDQN algorithm
    algorithm = DDQNAlgorithm(
        environment=env,
        hidden_layers=hidden_layers,
        learning_rate=args.lr,
        network_type=args.network_type,
        dueling=args.dueling,
        gamma=args.gamma,
        epsilon_start=args.epsilon_start,
        epsilon_end=args.epsilon_end,
        epsilon_decay=args.epsilon_decay,
        tau=args.tau,
        buffer_size=args.buffer_size,
        batch_size=args.batch_size,
        prioritized_replay=args.prioritized_replay,
        train_frequency=args.train_frequency,
        target_update_frequency=args.target_update_frequency,
        warm_up_steps=args.warm_up_steps,
        use_gpu=use_gpu
    )
    
    # Print device information
    device_info = algorithm.get_device_info()
    print("\nDevice Configuration:")
    for key, value in device_info.items():
        print(f"  {key}: {value}")
    
    # Print GPU memory info if available
    gpu_memory = algorithm.get_gpu_memory_info()
    if gpu_memory != "No GPU available":
        print("\nGPU Memory Information:")
        for gpu_info in gpu_memory:
            print(f"  GPU {gpu_info.get('gpu_id', 'Unknown')}: {gpu_info}")
    
    print(f"\nNetwork Architecture:")
    algorithm.get_network_summary()
    
    # Create training routine
    import datetime
    timestamp = datetime.datetime.now().strftime("%Y%m%d_%H%M%S")
    model_name = args.model_name or f"{args.env}_{timestamp}"
    model_path = os.path.join(dirs['models'], model_name)
    
    training = TrainingRoutine(
        algorithm=algorithm,
        max_episodes=args.episodes,
        max_steps_per_episode=args.max_steps,
        target_reward=args.target_reward,
        evaluation_frequency=args.eval_frequency,
        evaluation_episodes=args.eval_episodes,
        save_frequency=args.save_frequency,
        model_save_path=model_path,
        log_frequency=args.log_frequency
    )
    
    # Setup visualization
    viz = Visualization(save_path=dirs['plots'])
    
    # Add visualization callbacks
    def episode_callback(episode, metrics):
        if episode % 100 == 0:
            current_metrics = algorithm.get_metrics()
            viz.plot_training_progress(current_metrics, 
                                     save_name=f"progress_episode_{episode}",
                                     show=False)
    
    training.add_episode_callback(episode_callback)
    
    # Run training
    start_time = time.time()
    results = training.train()
    end_time = time.time()
    
    print(f"\nTraining completed in {end_time - start_time:.2f} seconds")
    
    # Save results
    results_path = os.path.join(dirs['results'], f"{model_name}_results.json")
    save_results(results, results_path)
    
    # Create final visualizations
    final_metrics = results['full_metrics']
    viz.create_training_dashboard(final_metrics, save_name=f"{model_name}_dashboard", show=False)
    viz.plot_reward_distribution(final_metrics['episode_rewards'], 
                                save_name=f"{model_name}_rewards", show=False)
    viz.save_metrics_summary(final_metrics, f"{model_name}_summary.txt")
    
    print(f"Results saved to: {results_path}")
    print(f"Model saved to: {model_path}")
    print(f"Plots saved to: {dirs['plots']}")
    
    # Optional pygame visualization after training
    if args.visualize_after_training:
        print("\n" + "="*60)
        print("STARTING POST-TRAINING VISUALIZATION")
        print("="*60)
        try:
            viz_results = training.visualize_trained_agent(
                num_episodes=args.visualization_episodes,
                fps=args.visualization_fps
            )
            print("Visualization completed successfully!")
        except Exception as e:
            print(f"Visualization failed: {e}")
            print("You can still test the agent with: python main.py test --env <env> --model <model_path>")


def test_agent(args):
    """Test a trained DDQN agent."""
    print("Testing DDQN Agent...")
    print(f"Environment: {args.env}")
    print(f"Model: {args.model}")
    
    # Setup directories
    dirs = setup_directories(args.output_dir)
    
    # Set random seed
    if args.seed is not None:
        np.random.seed(args.seed)
    
    # Create environment
    env = create_environment(args.env)
    
    # Create algorithm (dummy, just for loading)
    algorithm = DDQNAlgorithm(environment=env)
    
    # Load trained model
    try:
        algorithm.load_model(args.model)
        print("Model loaded successfully!")
    except Exception as e:
        print(f"Error loading model: {e}")
        return
    
    # Create training routine for testing
    training = TrainingRoutine(algorithm=algorithm)
    
    # Run tests
    results = training.test(num_episodes=args.episodes, render=args.render)
    
    # Save test results
    results_path = os.path.join(dirs['results'], "test_results.json")
    save_results(results, results_path)
    
    print(f"Test results saved to: {results_path}")


def visualize_results(args):
    """Visualize training results or trained agent."""
    
    # If model and env are provided, visualize the trained agent
    if args.model and args.env:
        print("Visualizing trained agent behavior...")
        
        # Create environment
        env = create_environment(args.env)
        
        # Create algorithm (dummy, just for loading)
        algorithm = DDQNAlgorithm(environment=env)
        
        # Load trained model
        try:
            algorithm.load_model(args.model)
            print("Model loaded successfully!")
        except Exception as e:
            print(f"Error loading model: {e}")
            return
        
        # Create training routine for visualization
        training = TrainingRoutine(algorithm=algorithm)
        
        # Run pygame visualization
        try:
            results = training.visualize_trained_agent(
                num_episodes=args.episodes,
                fps=args.fps
            )
            print("Agent visualization completed!")
        except Exception as e:
            print(f"Visualization error: {e}")
            print("Falling back to standard test...")
            training.test(num_episodes=args.episodes, render=True)
        
        return
    
    # Otherwise, visualize training results plots
    if not args.results:
        print("Please provide either:")
        print("  --results <path> for training result plots, or")
        print("  --model <path> --env <name> for agent visualization")
        return
    
    print("Visualizing training results...")
    
    # Load results
    with open(args.results, 'r') as f:
        results = json.load(f)
    
    # Setup visualization
    viz = Visualization(save_path=args.output_dir)
    
    # Extract metrics
    if 'full_metrics' in results:
        metrics = results['full_metrics']
    else:
        metrics = results
    
    # Create visualizations
    viz.create_training_dashboard(metrics, show=args.show)
    viz.plot_reward_distribution(metrics['episode_rewards'], show=args.show)
    
    if metrics.get('q_values_history'):
        viz.plot_q_values_analysis(metrics['q_values_history'], show=args.show)
    
    print(f"Training result visualizations saved to: {args.output_dir}")


def hyperparameter_sweep(args):
    """Perform hyperparameter sweep."""
    print("Starting Hyperparameter Sweep...")
    print(f"Parameter: {args.param}")
    print(f"Values: {args.values}")
    
    # Parse parameter values
    values = [float(x.strip()) for x in args.values.split(',')]
    
    # Setup directories
    dirs = setup_directories(args.output_dir)
    
    sweep_results = {}
    
    for value in values:
        print(f"\nTesting {args.param} = {value}")
        
        # Create environment
        env = create_environment(args.env)
        
        # Create algorithm with parameter value
        kwargs = {args.param.replace('-', '_'): value}
        algorithm = DDQNAlgorithm(environment=env, **kwargs)
        
        # Create training routine
        training = TrainingRoutine(
            algorithm=algorithm,
            max_episodes=args.episodes,
            evaluation_frequency=50,
            save_frequency=999999  # Don't save during sweep
        )
        
        # Run training
        results = training.train()
        sweep_results[str(value)] = results['full_metrics']
    
    # Save sweep results
    sweep_path = os.path.join(dirs['results'], f"sweep_{args.param}.json")
    save_results(sweep_results, sweep_path)
    
    # Create visualization
    viz = Visualization(save_path=dirs['plots'])
    viz.plot_hyperparameter_sensitivity(
        sweep_results, 
        args.param,
        save_name=f"sweep_{args.param}",
        show=False
    )
    
    print(f"Sweep results saved to: {sweep_path}")


def main():
    """Main entry point."""
    args = parse_arguments()
    
    if args.command == 'train':
        train_agent(args)
    elif args.command == 'test':
        test_agent(args)
    elif args.command == 'visualize':
        visualize_results(args)
    elif args.command == 'sweep':
        hyperparameter_sweep(args)
    else:
        print("Please specify a command: train, test, visualize, or sweep")
        print("Use --help for more information")


if __name__ == "__main__":
    main()
