"""
DDQN Agent implementation for reinforcement learning.
"""
import numpy as np
import tensorflow as tf
import random
from typing import Dict

# Import replay buffer from main framework
from ddqn.environment import Environment
from ddqn.replay import ReplayBuffer

# Import shared Network class
from ddqn.network import Network

# NEW: Import shared epsilon controller utilities
from ddqn.epsilon import AdaptiveEpsilon, ReplayMonitor


class DDQNAgent:
    """
    Double Deep Q-Network Agent with Local Observability.
    
    This agent uses two neural networks:
    1. Main network (online network): Used for action selection and training
    2. Target network: Used for computing target Q-values (updated with soft updates using tau)
    
    The agent operates with partial observability - it only perceives its immediate
    8-cell neighborhood (3x3 grid) including obstacle and goal information. This
    creates a more realistic scenario where the agent must learn to navigate
    based on limited local information.
    
    The Double DQN technique reduces overestimation bias by using the main network
    to select actions and the target network to evaluate them.
    
    Tau (τ) is used for soft target network updates, providing smoother learning
    compared to hard periodic updates. Each training step, the target network
    weights are updated as: target = (1 - τ) * target + τ * main
    
    Training frequency controls how often the network actually trains - training
    happens only every N steps to speed up learning and reduce computational cost.
    """
    
    def __init__(self, state_size, action_size, learning_rate=0.001, grid_size=5, environment: Environment | None=None, use_gpu=True, epsilon_decay=0.995, l2_regularization=0.01, batch_size=32):
        """
        Initialize the DDQN agent.
        
        Args:
            state_size (int or dict): Size of the state space (legacy) or dict with shapes
            action_size (int): Number of possible actions
            learning_rate (float): Learning rate for neural networks
            environment (Environment, optional): Reference to the environment for action validation
            use_gpu (bool): Whether to use GPU if available
        """
        # Handle both legacy int state_size and new dict format
        if isinstance(state_size, dict):
            self.state_shape = state_size
            input_shape = state_size
        elif isinstance(state_size, tuple):
            # State size is already a tuple
            self.state_shape = state_size
            input_shape = state_size
        else:
            # Legacy format - convert to simple tuple
            self.state_shape = (state_size,)
            input_shape = (state_size,)
            
        self.action_size = action_size
        self.environment = environment

        if environment is None:
            raise ValueError("Environment must be provided for DDQNAgent to validate actions.")
        
        # Hyperparameters
        self.epsilon = 1.0          # Exploration rate (start with full exploration)
        self.epsilon_min = 0.01     # Minimum exploration rate
        self.epsilon_decay = epsilon_decay   # Baseline decay factor (kept for compatibility)
        self.gamma = 0.95          # Discount factor for future rewards
        self.batch_size = batch_size       # Smaller batch size for simple environment
        self.target_update_freq = 100  # Less frequent target updates for stability
        self.tau = 0.001           # Soft update parameter for target network (τ)
        self.train_frequency = 3   # Train every N steps to speed up learning
        self.l2_regularization = l2_regularization  # Optional L2 regularization coefficient
        
        # Training tracking
        self.training_step = 0
        self.step_count = 0        # Count training steps (when replay() runs)
        self.env_steps = 0         # Count environment steps (every remember())
        
        # Neural networks - using shared Network class with dense dueling architecture
        self.main_network = Network(
            input_shape=input_shape,
            output_size=action_size,
            hidden_layers=environment.hidden_layers,
            learning_rate=learning_rate,
            network_type=environment.network_type,
            dueling=True,
            use_gpu=use_gpu
        )
        self.target_network = Network(
            input_shape=input_shape,
            output_size=action_size,
            hidden_layers=environment.hidden_layers,
            learning_rate=learning_rate,
            network_type=environment.network_type,
            dueling=True,
            use_gpu=use_gpu
        )

        if self.l2_regularization > 0:
            self._add_l2_regularization(self.l2_regularization)
        
        # Initialize target network with same weights as main network
        self.target_network.hard_update(self.main_network)
        
        # Experience replay buffer (smaller capacity for simple environment)
        self.replay_buffer = ReplayBuffer(capacity=4000, prioritized=True)

        # NEW: Shared adaptive epsilon components
        self.replay_monitor = ReplayMonitor(num_actions=action_size, buffer_max=self.replay_buffer.capacity)
        self._eps_details = {}
        self.eps_controller = AdaptiveEpsilon(
            eps_start=self.epsilon,
            eps_min=0.05,
            base_decay=0.0005,
            min_buffer_warmup=self.replay_buffer.capacity // 2,  # Start decaying after half buffer filled
            target_entropy_frac=0.6,
            num_actions=action_size,
        )
        self.epsilon = self.eps_controller.eps
        
        print("🤖 DDQN Agent created!")
        print(f"🎲 Initial epsilon: {self.epsilon}")
        print(f"🎯 Gamma (discount): {self.gamma}")
        print(f"📦 Batch size: {self.batch_size}")
        print(f"🧠 Replay Buffer: capacity={self.replay_buffer.capacity}, prioritized={self.replay_buffer.prioritized}")
        print(f"🔧 Tau (soft update): {self.tau}")
        print(f"🔄 Target update frequency: {self.target_update_freq}")
        print(f"⚡ Train frequency: every {self.train_frequency} steps")
        print(f"⚖️ L2 Regularization: {'Enabled' if self.l2_regularization > 0 else 'Disabled'}")
        print("Input shape:", (state_size,))
        print("Output shape:", action_size)

    def _add_l2_regularization(self, l2_coeff: float):
        """Add L2 regularization to the networks."""
        for layer in self.main_network.model.layers:
            if hasattr(layer, 'kernel_regularizer'):
                layer.kernel_regularizer = tf.keras.regularizers.l2(l2_coeff)
        
        for layer in self.target_network.model.layers:
            if hasattr(layer, 'kernel_regularizer'):
                layer.kernel_regularizer = tf.keras.regularizers.l2(l2_coeff)
    
    
    def act(self, state, training=True):
        """
        Choose an action using epsilon-greedy policy with boundary-aware action selection.
        
        Uses the environment's valid action methods to ensure boundary compliance.
        
        Args:
            state: Current state observation (dict with 'grid' and 'vector' or legacy array)
            training (bool): Whether in training mode (affects exploration)
            
        Returns:
            Selected action (boundary-aware)
        """
        # Get valid actions from environment if available
        if self.environment is not None:
            valid_actions = self.environment.get_valid_actions()
        else:
            # Fallback: use all actions if environment not available
            valid_actions = list(range(self.action_size))
        
        # Epsilon-greedy action selection from valid actions only
        if training and random.random() < self.epsilon:
            # Explore: choose random valid action
            action = random.choice(valid_actions)
        else:
            # Exploit: choose valid action with highest Q-value
            # Ensure state has batch dimension for network prediction
            if isinstance(state, dict):
                # New format: add batch dimension
                state_batch = {
                    'grid': np.expand_dims(state['grid'], axis=0),
                    'vector': np.expand_dims(state['vector'], axis=0)
                }
            else:
                # Legacy format
                if len(state.shape) == 1:
                    state_batch = state.reshape(1, -1)
                else:
                    state_batch = state
                    
            q_values = self.main_network.predict(state_batch)
            
            # Mask invalid actions by setting their Q-values to very low values
            masked_q_values = q_values[0].copy()
            for i in range(self.action_size):
                if i not in valid_actions:
                    masked_q_values[i] = -np.inf
            
            action = np.argmax(masked_q_values)
        
        return int(action)
    
    def remember(self, state, action, reward, next_state, done):
        """
        Store experience in replay buffer.
        
        Args:
            state: Current state
            action: Action taken
            reward: Reward received
            next_state: Next state
            done: Whether episode ended
        """
        self.replay_buffer.add(state, action, reward, next_state, done)
        # Monitor env step and buffer size; update epsilon per step
        self.env_steps += 1
        self.replay_monitor.on_env_step(action, stored_transition=True)
        self.replay_monitor.on_buffer_size(len(self.replay_buffer))
        sig = self.replay_monitor.snapshot()
        self.epsilon, self._eps_details = self.eps_controller.update(self.env_steps, sig)
    
    def replay(self):
        """
        Train the agent using experiences from the replay buffer.
        
        This implements the Double DQN learning algorithm with soft target updates:
        1. Check if enough experiences and if it's time to train (every N steps)
        2. Sample random batch from replay buffer
        3. Use main network to select actions for next states
        4. Use target network to evaluate selected actions
        5. Compute target Q-values using Bellman equation
        6. Train main network to predict target Q-values
        7. Soft update target network using tau parameter
        """
        # Don't train if we don't have enough experiences
        if not self.replay_buffer.is_ready(self.batch_size):
            return None
        
        # Increment step counter (training step)
        self.step_count += 1
        
        # Only train every N steps for faster learning
        if self.step_count % self.train_frequency != 0:
            return None
        
        # Sample batch from replay buffer
        sample_result = self.replay_buffer.sample(self.batch_size)
        states, actions, rewards, next_states, dones, weights, indices = sample_result
        
        # Get current Q-values from main network
        current_q_values = self.main_network.predict(states)
        
        # Double DQN: Use main network to select actions, target network to evaluate
        next_q_values_main = self.main_network.predict(next_states)  # Action selection
        next_q_values_target = self.target_network.predict(next_states)  # Action evaluation
        
        # Compute target Q-values
        targets = current_q_values.copy()
        td_targets_for_taken_actions = np.zeros(self.batch_size, dtype=np.float32)
        
        for i in range(self.batch_size):
            if dones[i]:
                # If episode ended, target is just the reward
                target = rewards[i]
            else:
                # Double DQN target calculation
                # Select action using main network
                best_action = np.argmax(next_q_values_main[i])
                # Evaluate action using target network
                target = rewards[i] + self.gamma * next_q_values_target[i][best_action]
            
            # Update target for the action that was taken
            targets[i][actions[i]] = target
            td_targets_for_taken_actions[i] = target
        
        # Compute TD errors for the sampled actions (for stats and PER)
        gathered_current = current_q_values[np.arange(self.batch_size), actions]
        td_errors = td_targets_for_taken_actions - gathered_current
        abs_td_errors = np.abs(td_errors)
        
        # Update priorities if using prioritized replay
        if indices is not None:
            # Small epsilon added inside buffer implementation
            self.replay_buffer.update_priorities(indices, abs_td_errors)
        
        # Feed TD errors (before fit) to the shared monitor
        self.replay_monitor.on_train_batch(td_errors)
        
        # Train the main network
        loss = self.main_network.train_on_batch(states, targets)
        
        # Soft update target network every training step with tau
        self.target_network.soft_update(self.main_network, self.tau)
        
        # Also do periodic hard updates for stability (optional, but can help)
        self.training_step += 1
        if self.training_step % self.target_update_freq == 0:
            print(f"🔄 Hard target network update at step {self.training_step} (soft updates happen every step with τ={self.tau})")
            self.target_network.hard_update(self.main_network)
        
        return loss
    
    def update_epsilon_on_success(self):
        """
        Update epsilon only when the agent successfully reaches the goal.
        This ensures exploration is only reduced when the agent demonstrates learning.
        """
        if self.epsilon > self.epsilon_min:
            self.epsilon *= self.epsilon_decay

    def update_epsilon_adaptive(self, episode_reward: float, action_counts: Dict[int, int], success: bool = False):
        """
        Per-episode hook for the shared adaptive epsilon controller: only updates
        reward trend statistics. Epsilon itself is updated per env step in remember().
        """
        self.replay_monitor.on_episode_end(episode_reward)

    def get_training_metrics(self) -> Dict[str, float]:
        """Expose recent training metrics for dashboards/logic."""
        stats = self.replay_buffer.get_statistics()
        sig = self.replay_monitor.snapshot()
        return {
            'epsilon': float(self.epsilon),
            'buffer_utilization': stats.get('utilization', 0.0),
            'td_error_mean': float(sig.td_mean),
            'td_error_std': float(sig.td_std),
            'reward_ema': float(sig.reward_ema),
            'action_entropy': float(sig.action_entropy),
        }

    def save_model(self, filepath: str):
        """Save the trained model."""
        self.main_network.save(f"{filepath}_main")
        self.target_network.save(f"{filepath}_target")
    
    def load_model(self, filepath: str):
        """Load a trained model."""
        self.main_network.load(f"{filepath}_main")
        self.target_network.load(f"{filepath}_target")
