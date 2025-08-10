"""
Double Deep Q-Network (DDQN) Algorithm implementation.
Combines DQN with target networks and double Q-learning to reduce overestimation bias.
"""
import numpy as np
import random
from typing import Optional, Dict, Any, Tuple, List
import tensorflow as tf

from .network import Network
from .replay import ReplayBuffer
from .environment import Environment


class DDQNAlgorithm:
    """
    Double Deep Q-Network implementation with various optimizations.
    """
    
    def __init__(
        self,
        environment: Environment,
        # Network parameters
        hidden_layers: List[int] = [512, 256],
        learning_rate: float = 1e-3,
        network_type: str = 'dense',
        dueling: bool = True,
        
        # Training parameters
        gamma: float = 0.99,
        epsilon_start: float = 1.0,
        epsilon_end: float = 0.01,
        epsilon_decay: float = 0.995,
        tau: float = 0.005,  # Soft update parameter
        
        # Replay buffer parameters
        buffer_size: int = 100000,
        batch_size: int = 32,
        prioritized_replay: bool = False,
        
        # Training schedule
        train_frequency: int = 4,
        target_update_frequency: int = 100,
        warm_up_steps: int = 1000,
        
        # Regularization
        gradient_clip_norm: Optional[float] = 10.0,
        l2_regularization: float = 1e-5,
        
        # Hardware
        use_gpu: bool = True
    ):
        """
        Initialize the DDQN algorithm.
        
        Args:
            environment: The environment to train on
            hidden_layers: Hidden layer sizes for neural networks
            learning_rate: Learning rate for optimizer
            network_type: Type of network ('dense', 'cnn', 'hybrid')
            dueling: Whether to use dueling architecture
            gamma: Discount factor
            epsilon_start: Initial epsilon for epsilon-greedy exploration
            epsilon_end: Final epsilon value
            epsilon_decay: Epsilon decay rate
            tau: Soft update parameter for target network
            buffer_size: Size of replay buffer
            batch_size: Batch size for training
            prioritized_replay: Whether to use prioritized experience replay
            train_frequency: How often to train (in steps)
            target_update_frequency: How often to update target network (in steps)
            warm_up_steps: Number of steps before training starts
            gradient_clip_norm: Gradient clipping norm (None to disable)
            l2_regularization: L2 regularization coefficient
            use_gpu: Whether to use GPU acceleration if available
        """
        self.env = environment
        self.gamma = gamma
        self.epsilon = epsilon_start
        self.epsilon_start = epsilon_start
        self.epsilon_end = epsilon_end
        self.epsilon_decay = epsilon_decay
        self.tau = tau
        self.batch_size = batch_size
        self.train_frequency = train_frequency
        self.target_update_frequency = target_update_frequency
        self.warm_up_steps = warm_up_steps
        self.gradient_clip_norm = gradient_clip_norm
        self.use_gpu = use_gpu
        
        # State tracking
        self.step_count = 0
        self.episode_count = 0
        self.training_step_count = 0
        
        # Networks
        input_shape = environment.observation_space_shape
        output_size = environment.action_space_size
        
        self.q_network = Network(
            input_shape=input_shape,
            output_size=output_size,
            hidden_layers=hidden_layers,
            learning_rate=learning_rate,
            network_type=network_type,
            dueling=dueling,
            use_gpu=use_gpu
        )
        
        self.target_network = Network(
            input_shape=input_shape,
            output_size=output_size,
            hidden_layers=hidden_layers,
            learning_rate=learning_rate,
            network_type=network_type,
            dueling=dueling,
            use_gpu=use_gpu
        )
        
        # Initialize target network with same weights
        self.target_network.hard_update(self.q_network)
        
        # Replay buffer
        self.replay_buffer = ReplayBuffer(
            capacity=buffer_size,
            prioritized=prioritized_replay
        )
        
        # Add L2 regularization to the model
        if l2_regularization > 0:
            self._add_l2_regularization(l2_regularization)
        
        # Metrics tracking
        self.metrics = {
            'episode_rewards': [],
            'episode_lengths': [],
            'loss_history': [],
            'q_values_history': [],
            'epsilon_history': []
        }
    
    def _add_l2_regularization(self, l2_coeff: float):
        """Add L2 regularization to the networks."""
        for layer in self.q_network.model.layers:
            if hasattr(layer, 'kernel_regularizer'):
                layer.kernel_regularizer = tf.keras.regularizers.l2(l2_coeff)
        
        for layer in self.target_network.model.layers:
            if hasattr(layer, 'kernel_regularizer'):
                layer.kernel_regularizer = tf.keras.regularizers.l2(l2_coeff)
    
    def act(self, state: np.ndarray, training: bool = True) -> int:
        """
        Select an action using epsilon-greedy policy.
        
        Args:
            state: Current state
            training: Whether in training mode (affects exploration)
            
        Returns:
            Selected action
        """
        if training and random.random() < self.epsilon:
            # Random action (exploration)
            return random.randint(0, self.env.action_space_size - 1)
        else:
            # Greedy action (exploitation)
            state_batch = np.expand_dims(state, axis=0)
            q_values = self.q_network.predict(state_batch)[0]
            return np.argmax(q_values)
    
    def store_experience(
        self,
        state: np.ndarray,
        action: int,
        reward: float,
        next_state: np.ndarray,
        done: bool
    ):
        """Store experience in replay buffer."""
        self.replay_buffer.add(state, action, reward, next_state, done)
    
    def train_step(self) -> Optional[float]:
        """
        Perform one training step.
        
        Returns:
            Training loss if training occurred, None otherwise
        """
        if not self.replay_buffer.is_ready(self.batch_size):
            return None
        
        # Sample batch from replay buffer
        batch = self.replay_buffer.sample(self.batch_size)
        states, actions, rewards, next_states, dones, weights, indices = batch
        
        # Compute target Q-values using Double DQN
        target_q_values = self._compute_target_q_values(
            rewards, next_states, dones
        )
        
        # Get current Q-values
        current_q_values = self.q_network.predict(states)
        
        # Create target values
        targets = current_q_values.copy()
        batch_indices = np.arange(self.batch_size)
        targets[batch_indices, actions] = target_q_values
        
        # Apply importance sampling weights if using prioritized replay
        if weights is not None:
            sample_weights = weights
        else:
            sample_weights = None
        
        # Train the network
        loss = self.q_network.train_on_batch(states, targets)
        
        # Update priorities if using prioritized replay
        if indices is not None:
            td_errors = np.abs(target_q_values - current_q_values[batch_indices, actions])
            self.replay_buffer.update_priorities(indices, td_errors)
        
        # Update training metrics
        self.training_step_count += 1
        self.metrics['loss_history'].append(loss)
        
        # Record average Q-values for monitoring
        avg_q_value = np.mean(current_q_values)
        self.metrics['q_values_history'].append(avg_q_value)
        
        return loss
    
    def _compute_target_q_values(
        self,
        rewards: np.ndarray,
        next_states: np.ndarray,
        dones: np.ndarray
    ) -> np.ndarray:
        """
        Compute target Q-values using Double DQN approach.
        
        Args:
            rewards: Batch of rewards
            next_states: Batch of next states
            dones: Batch of done flags
            
        Returns:
            Target Q-values
        """
        # Use main network to select actions (Double DQN)
        next_q_values_main = self.q_network.predict(next_states)
        next_actions = np.argmax(next_q_values_main, axis=1)
        
        # Use target network to evaluate actions
        next_q_values_target = self.target_network.predict(next_states)
        
        # Get Q-values for selected actions
        batch_indices = np.arange(len(next_actions))
        next_q_values = next_q_values_target[batch_indices, next_actions]
        
        # Compute target Q-values
        target_q_values = rewards + self.gamma * next_q_values * (1 - dones)
        
        return target_q_values
    
    def update_target_network(self):
        """Update target network using soft update."""
        self.target_network.soft_update(self.q_network, self.tau)
    
    def update_epsilon(self):
        """Update epsilon for exploration."""
        self.epsilon = max(
            self.epsilon_end,
            self.epsilon * self.epsilon_decay
        )
        self.metrics['epsilon_history'].append(self.epsilon)
    
    def step(self, state: np.ndarray, action: int) -> Tuple[np.ndarray, float, bool, Dict[str, Any]]:
        """Execute environment step and handle training."""
        next_state, reward, done, info = self.env.step(action)
        
        # Store experience
        self.store_experience(state, action, reward, next_state, done)
        
        # Update step counter
        self.step_count += 1
        
        # Train if conditions are met
        if (self.step_count >= self.warm_up_steps and 
            self.step_count % self.train_frequency == 0):
            self.train_step()
        
        # Update target network
        if self.step_count % self.target_update_frequency == 0:
            self.update_target_network()
        
        return next_state, reward, done, info
    
    def reset(self) -> np.ndarray:
        """Reset environment and return initial state."""
        state = self.env.reset()
        return state
    
    def end_episode(self, episode_reward: float, episode_length: int):
        """Handle end of episode tasks."""
        self.episode_count += 1
        self.metrics['episode_rewards'].append(episode_reward)
        self.metrics['episode_lengths'].append(episode_length)
        
        # Update exploration
        self.update_epsilon()
    
    def save_model(self, filepath: str):
        """Save the trained model."""
        self.q_network.save(f"{filepath}_main")
        self.target_network.save(f"{filepath}_target")
    
    def load_model(self, filepath: str):
        """Load a trained model."""
        self.q_network.load(f"{filepath}_main")
        self.target_network.load(f"{filepath}_target")
    
    def get_metrics(self) -> Dict[str, Any]:
        """Get training metrics."""
        metrics = self.metrics.copy()
        metrics.update({
            'step_count': self.step_count,
            'episode_count': self.episode_count,
            'training_step_count': self.training_step_count,
            'current_epsilon': self.epsilon,
            'buffer_size': len(self.replay_buffer),
            'buffer_stats': self.replay_buffer.get_statistics()
        })
        return metrics
    
    def get_network_summary(self):
        """Print network architecture summary."""
        print("Main Network:")
        self.q_network.summary()
        print("\nTarget Network:")
        self.target_network.summary()
    
    def get_device_info(self) -> Dict[str, Any]:
        """Get device and GPU information."""
        return self.q_network.get_device_info()
    
    def get_gpu_memory_info(self):
        """Get GPU memory usage information."""
        return Network.get_gpu_memory_info()
