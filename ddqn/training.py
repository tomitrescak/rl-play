"""
Training routine for DDQN algorithm.
Handles the training loop, logging, and episode management.
"""
import numpy as np
import time
from typing import Dict, Any, Optional, Callable, List
from tqdm import tqdm

from .algorithm import DDQNAlgorithm
from .environment import Environment

# Optional pygame import for visualization
try:
    from .pygame_visualizer import EnvironmentVisualizer
    PYGAME_AVAILABLE = True
except ImportError:
    PYGAME_AVAILABLE = False
    print("Pygame not available. Real-time visualization disabled.")


class TrainingRoutine:
    """
    Manages the training process for DDQN algorithm.
    Provides comprehensive logging, monitoring, and early stopping.
    """
    
    def __init__(
        self,
        algorithm: DDQNAlgorithm,
        max_episodes: int = 1000,
        max_steps_per_episode: int = 1000,
        target_reward: Optional[float] = None,
        evaluation_frequency: int = 100,
        evaluation_episodes: int = 10,
        save_frequency: int = 100,
        model_save_path: str = "models/ddqn_model",
        log_frequency: int = 10,
        early_stopping_patience: int = 100,
        early_stopping_threshold: float = 0.01
    ):
        """
        Initialize the training routine.
        
        Args:
            algorithm: DDQN algorithm instance
            max_episodes: Maximum number of training episodes
            max_steps_per_episode: Maximum steps per episode
            target_reward: Target average reward for early stopping
            evaluation_frequency: How often to evaluate (in episodes)
            evaluation_episodes: Number of episodes for evaluation
            save_frequency: How often to save the model (in episodes)
            model_save_path: Path to save models
            log_frequency: How often to log progress (in episodes)
            early_stopping_patience: Episodes to wait for improvement
            early_stopping_threshold: Minimum improvement threshold
        """
        self.algorithm = algorithm
        self.max_episodes = max_episodes
        self.max_steps_per_episode = max_steps_per_episode
        self.target_reward = target_reward
        self.evaluation_frequency = evaluation_frequency
        self.evaluation_episodes = evaluation_episodes
        self.save_frequency = save_frequency
        self.model_save_path = model_save_path
        self.log_frequency = log_frequency
        self.early_stopping_patience = early_stopping_patience
        self.early_stopping_threshold = early_stopping_threshold
        
        # Training state
        self.training_start_time = None
        self.best_avg_reward = float('-inf')
        self.episodes_without_improvement = 0
        self.evaluation_rewards = []
        
        # Callbacks
        self.episode_callbacks: List[Callable] = []
        self.training_callbacks: List[Callable] = []
    
    def add_episode_callback(self, callback: Callable[[int, Dict[str, Any]], None]):
        """
        Add a callback function to be called after each episode.
        
        Args:
            callback: Function that takes (episode_num, metrics) as arguments
        """
        self.episode_callbacks.append(callback)
    
    def add_training_callback(self, callback: Callable[[Dict[str, Any]], None]):
        """
        Add a callback function to be called during training.
        
        Args:
            callback: Function that takes metrics as argument
        """
        self.training_callbacks.append(callback)
    
    def train(self) -> Dict[str, Any]:
        """
        Run the training loop.
        
        Returns:
            Training results and metrics
        """
        print(f"Starting DDQN training for {self.max_episodes} episodes...")
        print(f"Environment: {self.algorithm.env.name}")
        print(f"Observation space: {self.algorithm.env.observation_space_shape}")
        print(f"Action space: {self.algorithm.env.action_space_size}")
        print("-" * 60)
        
        self.training_start_time = time.time()
        
        # Training loop
        with tqdm(total=self.max_episodes, desc="Training") as pbar:
            for episode in range(1, self.max_episodes + 1):
                episode_metrics = self._train_episode(episode)
                
                # Update progress bar
                pbar.set_postfix({
                    'Reward': f"{episode_metrics['reward']:.2f}",
                    'Epsilon': f"{self.algorithm.epsilon:.3f}",
                    'Steps': episode_metrics['steps']
                })
                pbar.update(1)
                
                # Execute episode callbacks
                for callback in self.episode_callbacks:
                    callback(episode, episode_metrics)
                
                # Preview for simple grid world every 50 episodes
                if (episode % 50 == 0 and 
                    hasattr(self.algorithm.env, 'render_with_info') and
                    'simple' in self.algorithm.env.name.lower()):
                    self._show_preview(episode, episode_metrics)
                
                # Logging
                if episode % self.log_frequency == 0:
                    self._log_progress(episode, episode_metrics)
                
                # Evaluation
                if episode % self.evaluation_frequency == 0:
                    eval_reward = self._evaluate()
                    self.evaluation_rewards.append(eval_reward)
                    
                    # Check for improvement
                    if eval_reward > self.best_avg_reward + self.early_stopping_threshold:
                        self.best_avg_reward = eval_reward
                        self.episodes_without_improvement = 0
                        
                        # Save best model
                        self.algorithm.save_model(f"{self.model_save_path}_best")
                    else:
                        self.episodes_without_improvement += self.evaluation_frequency
                    
                    # Early stopping check
                    if (self.target_reward is not None and 
                        eval_reward >= self.target_reward):
                        print(f"\nTarget reward {self.target_reward} reached!")
                        break
                    
                    if self.episodes_without_improvement >= self.early_stopping_patience:
                        print(f"\nEarly stopping: No improvement for {self.early_stopping_patience} episodes")
                        break
                
                # Model saving
                if episode % self.save_frequency == 0:
                    self.algorithm.save_model(f"{self.model_save_path}_episode_{episode}")
                
                # Execute training callbacks
                for callback in self.training_callbacks:
                    callback(self.algorithm.get_metrics())
        
        # Final evaluation and summary
        final_eval_reward = self._evaluate()
        training_time = time.time() - self.training_start_time
        
        results = self._compile_results(training_time, final_eval_reward)
        self._print_training_summary(results)
        
        return results
    
    def _train_episode(self, episode_num: int) -> Dict[str, Any]:
        """
        Train for one episode.
        
        Args:
            episode_num: Current episode number
            
        Returns:
            Episode metrics
        """
        state = self.algorithm.reset()
        episode_reward = 0.0
        episode_steps = 0
        episode_loss = []
        
        for step in range(self.max_steps_per_episode):
            # Select action
            action = self.algorithm.act(state, training=True)
            
            # Take environment step
            next_state, reward, done, info = self.algorithm.step(state, action)
            
            episode_reward += reward
            episode_steps += 1
            
            # Update state
            state = next_state
            
            # Check if episode is done
            if done:
                break
        
        # End episode
        self.algorithm.end_episode(episode_reward, episode_steps)
        
        return {
            'episode': episode_num,
            'reward': episode_reward,
            'steps': episode_steps,
            'epsilon': self.algorithm.epsilon,
            'buffer_size': len(self.algorithm.replay_buffer)
        }
    
    def _evaluate(self, render: bool = False) -> float:
        """
        Evaluate the current policy.
        
        Args:
            render: Whether to render during evaluation
            
        Returns:
            Average evaluation reward
        """
        eval_rewards = []
        
        for _ in range(self.evaluation_episodes):
            state = self.algorithm.reset()
            episode_reward = 0.0
            
            for _ in range(self.max_steps_per_episode):
                # Use greedy policy (no exploration)
                action = self.algorithm.act(state, training=False)
                
                # Take environment step
                next_state, reward, done, info = self.algorithm.env.step(action)
                episode_reward += reward
                
                if render:
                    self.algorithm.env.render()
                
                state = next_state
                
                if done:
                    break
            
            eval_rewards.append(episode_reward)
        
        return np.mean(eval_rewards)
    
    def _log_progress(self, episode: int, episode_metrics: Dict[str, Any]):
        """Log training progress."""
        metrics = self.algorithm.get_metrics()
        
        print(f"\nEpisode {episode}/{self.max_episodes}")
        print(f"Episode Reward: {episode_metrics['reward']:.2f}")
        print(f"Episode Steps: {episode_metrics['steps']}")
        print(f"Epsilon: {self.algorithm.epsilon:.4f}")
        print(f"Buffer Size: {len(self.algorithm.replay_buffer)}")
        
        if len(metrics['episode_rewards']) >= 100:
            avg_reward_100 = np.mean(metrics['episode_rewards'][-100:])
            print(f"Average Reward (last 100): {avg_reward_100:.2f}")
        
        if len(metrics['loss_history']) > 0:
            recent_loss = np.mean(metrics['loss_history'][-100:])
            print(f"Recent Average Loss: {recent_loss:.6f}")
        
        if len(self.evaluation_rewards) > 0:
            print(f"Last Evaluation Reward: {self.evaluation_rewards[-1]:.2f}")
    
    def _compile_results(self, training_time: float, final_eval_reward: float) -> Dict[str, Any]:
        """Compile final training results."""
        metrics = self.algorithm.get_metrics()
        
        results = {
            'training_time': training_time,
            'total_episodes': len(metrics['episode_rewards']),
            'total_steps': metrics['step_count'],
            'final_evaluation_reward': final_eval_reward,
            'best_evaluation_reward': self.best_avg_reward,
            'average_episode_reward': np.mean(metrics['episode_rewards']) if metrics['episode_rewards'] else 0,
            'average_episode_length': np.mean(metrics['episode_lengths']) if metrics['episode_lengths'] else 0,
            'final_epsilon': self.algorithm.epsilon,
            'training_steps': metrics['training_step_count'],
            'evaluation_rewards': self.evaluation_rewards,
            'full_metrics': metrics
        }
        
        return results
    
    def _print_training_summary(self, results: Dict[str, Any]):
        """Print training summary."""
        print("\n" + "="*60)
        print("TRAINING COMPLETED")
        print("="*60)
        print(f"Total Training Time: {results['training_time']:.2f} seconds")
        print(f"Total Episodes: {results['total_episodes']}")
        print(f"Total Environment Steps: {results['total_steps']}")
        print(f"Total Training Steps: {results['training_steps']}")
        print(f"Final Evaluation Reward: {results['final_evaluation_reward']:.2f}")
        print(f"Best Evaluation Reward: {results['best_evaluation_reward']:.2f}")
        print(f"Average Episode Reward: {results['average_episode_reward']:.2f}")
        print(f"Average Episode Length: {results['average_episode_length']:.1f}")
        print(f"Final Epsilon: {results['final_epsilon']:.4f}")
        print("="*60)
    
    def test(self, num_episodes: int = 10, render: bool = True) -> Dict[str, Any]:
        """
        Test the trained agent.
        
        Args:
            num_episodes: Number of test episodes
            render: Whether to render during testing
            
        Returns:
            Test results
        """
        print(f"\nTesting agent for {num_episodes} episodes...")
        
        test_rewards = []
        test_lengths = []
        
        for episode in range(num_episodes):
            state = self.algorithm.reset()
            episode_reward = 0.0
            episode_length = 0
            
            for step in range(self.max_steps_per_episode):
                action = self.algorithm.act(state, training=False)
                next_state, reward, done, info = self.algorithm.env.step(action)
                
                episode_reward += reward
                episode_length += 1
                
                if render:
                    self.algorithm.env.render()
                    time.sleep(0.01)  # Small delay for visualization
                
                state = next_state
                
                if done:
                    break
            
            test_rewards.append(episode_reward)
            test_lengths.append(episode_length)
            
            print(f"Test Episode {episode + 1}: Reward = {episode_reward:.2f}, Length = {episode_length}")
        
        results = {
            'average_reward': np.mean(test_rewards),
            'std_reward': np.std(test_rewards),
            'min_reward': np.min(test_rewards),
            'max_reward': np.max(test_rewards),
            'average_length': np.mean(test_lengths),
            'all_rewards': test_rewards,
            'all_lengths': test_lengths
        }
        
        print(f"\nTest Results:")
        print(f"Average Reward: {results['average_reward']:.2f} ± {results['std_reward']:.2f}")
        print(f"Reward Range: [{results['min_reward']:.2f}, {results['max_reward']:.2f}]")
        print(f"Average Episode Length: {results['average_length']:.1f}")
        
        return results
    
    def visualize_trained_agent(self, num_episodes: int = 5, fps: int = 10) -> Dict[str, Any]:
        """
        Visualize the trained agent using pygame (for custom environments).
        
        Args:
            num_episodes: Number of episodes to visualize
            fps: Frames per second for visualization
            
        Returns:
            Visualization results
        """
        if not PYGAME_AVAILABLE:
            print("Pygame not available. Cannot start visualization.")
            print("Please install pygame: pip install pygame")
            return self.test(num_episodes, render=True)
        
        # Check if environment supports pygame visualization
        if not hasattr(self.algorithm.env, 'grid_size'):
            print(f"Environment {self.algorithm.env.name} doesn't support pygame visualization.")
            print("Using standard text rendering...")
            return self.test(num_episodes, render=True)
        
        print(f"\nStarting pygame visualization for {num_episodes} episodes...")
        print("Controls:")
        print("  - ESC: Quit visualization")
        print("  - R: Reset visualization stats")
        print("  - SPACE: Pause/unpause (if implemented)")
        
        # Create visualizer
        try:
            visualizer = EnvironmentVisualizer(
                environment=self.algorithm.env,
                agent=self.algorithm,
                width=1000,
                height=700,
                fps=fps,
                title=f"DDQN Agent - {self.algorithm.env.name}"
            )
            
            # Start visualization in background
            visualizer.start_async()
            
            test_rewards = []
            test_lengths = []
            
            for episode in range(num_episodes):
                state = self.algorithm.reset()
                episode_reward = 0.0
                episode_length = 0
                
                # Update episode info in visualizer
                visualizer.set_episode_info(
                    episode=episode + 1,
                    step=0,
                    total_reward=0.0,
                    epsilon=self.algorithm.epsilon
                )
                
                for step in range(self.max_steps_per_episode):
                    action = self.algorithm.act(state, training=False)
                    next_state, reward, done, info = self.algorithm.env.step(action)
                    
                    episode_reward += reward
                    episode_length += 1
                    
                    # Update visualizer
                    visualizer.update(state, action, reward, next_state, done, info)
                    visualizer.set_episode_info(
                        episode=episode + 1,
                        step=step + 1,
                        total_reward=episode_reward,
                        epsilon=self.algorithm.epsilon
                    )
                    
                    # Control visualization speed
                    time.sleep(1.0 / fps)
                    
                    state = next_state
                    
                    if done:
                        break
                
                test_rewards.append(episode_reward)
                test_lengths.append(episode_length)
                
                print(f"Visualization Episode {episode + 1}: Reward = {episode_reward:.2f}, Length = {episode_length}")
                
                # Pause between episodes
                time.sleep(2.0)
            
            # Keep visualization open for a bit
            print("\nVisualization complete. Window will stay open for 10 seconds...")
            print("You can close it manually or wait for auto-close.")
            time.sleep(10.0)
            
            # Close visualizer
            visualizer.stop()
            
            results = {
                'average_reward': np.mean(test_rewards),
                'std_reward': np.std(test_rewards),
                'min_reward': np.min(test_rewards),
                'max_reward': np.max(test_rewards),
                'average_length': np.mean(test_lengths),
                'all_rewards': test_rewards,
                'all_lengths': test_lengths,
                'visualization_type': 'pygame'
            }
            
            print(f"\nVisualization Results:")
            print(f"Average Reward: {results['average_reward']:.2f} ± {results['std_reward']:.2f}")
            print(f"Reward Range: [{results['min_reward']:.2f}, {results['max_reward']:.2f}]")
            print(f"Average Episode Length: {results['average_length']:.1f}")
            
            return results
            
        except Exception as e:
            print(f"Error during pygame visualization: {e}")
            print("Falling back to standard text rendering...")
            return self.test(num_episodes, render=True)
    
    def _show_preview(self, episode: int, episode_metrics: Dict[str, Any]):
        """Show a preview of the trained agent for simple grid world environment."""
        print(f"\n🎮 Showing training preview for episode {episode}...")
        
        # Run a demonstration episode
        state = self.algorithm.env.reset()
        total_reward = 0
        steps = 0
        action_names = ['Up', 'Right', 'Down', 'Left']
        
        # Prepare episode info for visualization
        metrics = self.algorithm.get_metrics()
        successful_episodes = sum(1 for r in metrics['episode_rewards'] if r > 5.0)
        
        episode_info = {
            'episode': f"Preview {episode}",
            'step': 0,
            'total_reward': 0.0,
            'epsilon': self.algorithm.epsilon,
            'buffer_size': len(self.algorithm.replay_buffer),
            'successful_episodes': successful_episodes,
            'avg_loss': np.mean(metrics['loss_history'][-50:]) if metrics['loss_history'] else 0.0,
            'learning_rate': 0,
            'last_action': 0,
            'result': 'Demonstrating current policy...'
        }
        
        # Show initial state
        self.algorithm.env.render_with_info(episode_info)
        time.sleep(0.5)
        
        # Run episode with visualization
        for step in range(15):  # Max 15 steps to prevent infinite loops
            # Use greedy policy (no exploration)
            action = self.algorithm.act(state, training=False)
            
            # Take step
            next_state, reward, done, info = self.algorithm.env.step(action)
            total_reward += reward
            steps += 1
            
            # Update episode info
            episode_info.update({
                'step': step + 1,
                'total_reward': total_reward,
                'last_action': action,
                'result': f'Step {step + 1}: {action_names[action]}'
            })
            
            # Show current state
            self.algorithm.env.render_with_info(episode_info)
            time.sleep(0.3)  # Pause between steps
            
            if done:
                # Show final result
                if total_reward > 5:
                    final_result = f'SUCCESS! Goal reached in {steps} steps'
                else:
                    final_result = f'Failed. Score: {total_reward:.1f}'
                
                episode_info.update({
                    'result': final_result
                })
                self.algorithm.env.render_with_info(episode_info)
                time.sleep(1.5)
                break
            
            state = next_state
        
        print(f"🎯 Preview complete: {total_reward:.2f} in {steps} steps")
        print("🔄 Continuing training...\n")
