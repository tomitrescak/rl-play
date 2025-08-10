"""
Simplified DDQN Core Components for Learning

This module contains the essential components of DDQN in a simplified, well-documented form.
Perfect for understanding the core concepts without getting lost in advanced features.

Components:
1. SimpleEnvironment - Basic RL environment interface
2. SimpleNetwork - Neural network for Q-value approximation  
3. SimpleReplayBuffer - Experience replay for stable learning
4. SimpleDDQNAgent - The complete DDQN agent

Each component is heavily documented to explain the "why" behind each design choice.
"""

import numpy as np
import tensorflow as tf
from tensorflow import keras
import random
from collections import deque
from abc import ABC, abstractmethod


class SimpleEnvironment(ABC):
    """
    Abstract base class for RL environments.
    
    This defines the interface that all environments must implement.
    Following this interface ensures compatibility with any RL agent.
    
    Key Concepts:
    - State: Current situation of the environment
    - Action: What the agent can do
    - Reward: Feedback signal for the agent
    - Episode: A complete sequence from start to terminal state
    """
    
    @abstractmethod
    def reset(self):
        """
        Reset environment to initial state.
        
        Returns:
            Initial state observation
        """
        pass
    
    @abstractmethod
    def step(self, action):
        """
        Execute one time step within the environment.
        
        Args:
            action: Action chosen by the agent
            
        Returns:
            tuple: (observation, reward, done, info)
                - observation: Agent's observation of current state
                - reward: Reward as result of taking action
                - done: Whether episode has ended
                - info: Additional information (usually dict)
        """
        pass
    
    @abstractmethod
    def render(self):
        """Display/visualize the current state of the environment."""
        pass


class SimpleGridWorld(SimpleEnvironment):
    """
    Educational 5x5 Grid World Environment.
    
    This environment demonstrates key RL concepts:
    - Sparse rewards (only at goal and obstacles)
    - Terminal states (goal and obstacles end episode)
    - State representation (position -> one-hot vector)
    - Action space (4 discrete actions)
    
    Learning Objectives:
    - Understand how states, actions, and rewards interact
    - See how agents learn to avoid negative rewards
    - Observe how exploration helps find optimal paths
    """
    
    def __init__(self, size=5, random_obstacles=False):
        """
        Initialize the grid world.
        
        Args:
            size (int): Size of the square grid (default 5x5)
            random_obstacles (bool): Whether to randomize obstacle positions
        """
        self.size = size
        self.start_pos = (0, 0)
        self.goal_pos = (size-1, size-1)
        
        # Define obstacles - these create interesting learning scenarios
        if random_obstacles:
            self.obstacles = self._generate_random_obstacles()
        else:
            # Fixed obstacles create a consistent learning environment
            self.obstacles = {(0, 3), (1, 1), (2, 3), (3, 0)}
        
        # Current state
        self.current_pos = self.start_pos
        self.done = False
        self.step_count = 0
        
        # Action mapping for interpretability
        self.action_names = {0: 'Up', 1: 'Right', 2: 'Down', 3: 'Left'}
        
        print(f"🌍 GridWorld ({size}x{size}) created!")
        print(f"📍 Start: {self.start_pos} → Goal: {self.goal_pos}")
        print(f"🚧 Obstacles: {self.obstacles}")
    
    def _generate_random_obstacles(self):
        """Generate random obstacle positions (avoiding start and goal)."""
        obstacles = set()
        num_obstacles = max(1, self.size // 2)
        
        while len(obstacles) < num_obstacles:
            pos = (random.randint(0, self.size-1), random.randint(0, self.size-1))
            if pos != self.start_pos and pos != self.goal_pos:
                obstacles.add(pos)
        
        return obstacles
    
    def reset(self):
        """Reset to starting position."""
        self.current_pos = self.start_pos
        self.done = False
        self.step_count = 0
        return self._get_state()
    
    def step(self, action):
        """
        Take one step in the environment.
        
        Reward Structure (important for learning):
        - Goal reached: +10 (large positive reward encourages goal-seeking)
        - Hit obstacle: -5 (negative reward discourages dangerous actions)
        - Hit boundary: -1 (mild penalty for invalid moves)
        - Normal step: -0.01 (tiny penalty encourages efficiency)
        
        This reward structure teaches the agent to:
        1. Seek the goal (highest reward)
        2. Avoid obstacles (negative reward)
        3. Find efficient paths (step penalty)
        """
        if self.done:
            return self._get_state(), 0, True, {}
        
        # Map actions to position changes
        action_effects = {
            0: (-1, 0),  # Up: decrease row
            1: (0, 1),   # Right: increase column  
            2: (1, 0),   # Down: increase row
            3: (0, -1)   # Left: decrease column
        }
        
        dy, dx = action_effects[action]
        new_y = self.current_pos[0] + dy
        new_x = self.current_pos[1] + dx
        new_pos = (new_y, new_x)
        
        # Check if new position is valid
        if (new_y < 0 or new_y >= self.size or 
            new_x < 0 or new_x >= self.size):
            # Hit boundary - stay in place, get penalty
            reward = -1.0
            # Don't update position
        else:
            # Valid move - update position
            self.current_pos = new_pos
            
            # Calculate reward based on new position
            if new_pos == self.goal_pos:
                reward = 10.0
                self.done = True
            elif new_pos in self.obstacles:
                reward = -5.0
                self.done = True
            else:
                reward = -0.01  # Small penalty to encourage efficiency
        
        self.step_count += 1
        
        # Prevent infinite episodes
        if self.step_count >= 50:
            self.done = True
            reward -= 1.0  # Additional penalty for taking too long
        
        info = {
            'position': self.current_pos,
            'step_count': self.step_count,
            'action_name': self.action_names[action]
        }
        
        return self._get_state(), reward, self.done, info
    
    def _get_state(self):
        """
        Convert position to state representation.
        
        We use one-hot encoding: a vector where only one element is 1.
        This clearly represents which grid cell the agent is in.
        
        Alternative representations could be:
        - Raw coordinates: [row, col]
        - Binary encoding: More compact but harder to learn
        - Image-like: 2D array with agent position marked
        """
        state = np.zeros(self.size * self.size, dtype=np.float32)
        index = self.current_pos[0] * self.size + self.current_pos[1]
        state[index] = 1.0
        return state
    
    def render(self):
        """Display the current grid state."""
        print("\n" + "="*20)
        grid = [['.' for _ in range(self.size)] for _ in range(self.size)]
        
        # Place obstacles
        for obs in self.obstacles:
            grid[obs[0]][obs[1]] = '🚧'
        
        # Place goal
        grid[self.goal_pos[0]][self.goal_pos[1]] = '🎯'
        
        # Place agent (overwrites if at goal)
        grid[self.current_pos[0]][self.current_pos[1]] = '🤖'
        
        # Print grid with coordinates
        print("   " + " ".join([str(i) for i in range(self.size)]))
        for i, row in enumerate(grid):
            print(f"{i}: " + " ".join(row))
        print("="*20)


class SimpleReplayBuffer:
    """
    Experience Replay Buffer for DDQN.
    
    Key Learning Concepts:
    
    1. WHY Experience Replay?
       - Breaks correlation between consecutive experiences
       - Allows multiple learning updates from single experience
       - Improves sample efficiency
       
    2. HOW it works:
       - Store experiences: (state, action, reward, next_state, done)
       - Sample random batches for training
       - Prevents catastrophic forgetting
       
    3. WHEN to use:
       - Essential for deep RL with neural networks
       - Particularly important in environments with correlated states
    """
    
    def __init__(self, capacity=10000):
        """
        Initialize the replay buffer.
        
        Args:
            capacity (int): Maximum number of experiences to store
                           When full, oldest experiences are discarded
        """
        # Use deque for efficient operations at both ends
        self.buffer = deque(maxlen=capacity)
        self.capacity = capacity
        
        print(f"🧠 Experience Replay Buffer initialized")
        print(f"📦 Capacity: {capacity} experiences")
        print(f"💡 Purpose: Break correlation, improve learning stability")
    
    def add(self, state, action, reward, next_state, done):
        """
        Store an experience tuple.
        
        Experience Format:
        - state: What the agent observed
        - action: What the agent did
        - reward: What reward was received
        - next_state: What happened after the action
        - done: Whether the episode ended
        
        This is the core data that drives learning!
        """
        experience = (
            np.array(state, dtype=np.float32),
            action,
            reward,
            np.array(next_state, dtype=np.float32),
            done
        )
        self.buffer.append(experience)
    
    def sample(self, batch_size):
        """
        Sample a random batch of experiences for training.
        
        Random sampling is crucial because:
        - It breaks temporal correlations
        - It ensures diverse training data
        - It prevents overfitting to recent experiences
        
        Args:
            batch_size (int): Number of experiences to sample
            
        Returns:
            tuple: Separated arrays of (states, actions, rewards, next_states, dones)
        """
        if len(self.buffer) < batch_size:
            raise ValueError(f"Buffer has {len(self.buffer)} experiences, need {batch_size}")
        
        # Randomly sample without replacement
        batch = random.sample(self.buffer, batch_size)
        
        # Separate the experience components
        states = np.array([exp[0] for exp in batch])
        actions = np.array([exp[1] for exp in batch])
        rewards = np.array([exp[2] for exp in batch])
        next_states = np.array([exp[3] for exp in batch])
        dones = np.array([exp[4] for exp in batch])
        
        return states, actions, rewards, next_states, dones
    
    def __len__(self):
        """Return current number of experiences stored."""
        return len(self.buffer)
    
    def is_ready(self, min_size):
        """Check if buffer has enough experiences for training."""
        return len(self.buffer) >= min_size


class SimpleQNetwork:
    """
    Neural Network for Q-Value Approximation.
    
    Key Learning Concepts:
    
    1. Q-Values: Expected future reward for taking action 'a' in state 's'
       Q(s,a) = E[reward + γ * max Q(s',a') | s,a]
       
    2. Function Approximation: 
       - Use neural network to approximate Q-function
       - Input: state representation
       - Output: Q-value for each possible action
       
    3. Why Deep Networks?
       - Can handle high-dimensional state spaces
       - Learn complex patterns and representations
       - Generalize to unseen states
    """
    
    def __init__(self, state_size, action_size, learning_rate=0.001, network_name="Q-Network"):
        """
        Initialize the Q-Network.
        
        Args:
            state_size (int): Dimension of state space
            action_size (int): Number of possible actions
            learning_rate (float): How fast the network learns
            network_name (str): Name for identification
        """
        self.state_size = state_size
        self.action_size = action_size
        self.learning_rate = learning_rate
        self.network_name = network_name
        
        # Build the neural network
        self.model = self._build_network()
        
        print(f"🧮 {network_name} created!")
        print(f"📥 Input: {state_size} (state features)")
        print(f"📤 Output: {action_size} (Q-values)")
        print(f"🎯 Learning rate: {learning_rate}")
    
    def _build_network(self):
        """
        Build the neural network architecture.
        
        Architecture Design Principles:
        1. Start simple: 2-3 hidden layers often sufficient
        2. Use ReLU activation: Prevents vanishing gradients
        3. Output layer is linear: Q-values can be any real number
        4. Layer sizes: Generally decrease toward output
        
        This network is designed for grid world but can be adapted.
        """
        model = keras.Sequential([
            # Input layer (implicit - defined by first Dense layer)
            
            # Hidden layer 1: Extract features from state
            keras.layers.Dense(
                64, 
                activation='relu', 
                input_shape=(self.state_size,),
                name='hidden_1'
            ),
            
            # Hidden layer 2: Combine features for decision making
            keras.layers.Dense(
                64, 
                activation='relu',
                name='hidden_2'
            ),
            
            # Output layer: Q-value for each action
            keras.layers.Dense(
                self.action_size, 
                activation='linear',  # Linear because Q-values can be any real number
                name='q_values'
            )
        ], name=self.network_name)
        
        # Compile with appropriate loss and optimizer
        model.compile(
            optimizer=keras.optimizers.Adam(learning_rate=self.learning_rate),
            loss='mse',  # Mean Squared Error for regression task
            metrics=['mae']  # Mean Absolute Error for monitoring
        )
        
        return model
    
    def predict(self, state):
        """
        Predict Q-values for given state(s).
        
        Args:
            state: Single state or batch of states
            
        Returns:
            Q-values for all actions
        """
        # Ensure correct shape for prediction
        if len(state.shape) == 1:
            state = state.reshape(1, -1)
        
        return self.model.predict(state, verbose=0)
    
    def train_on_batch(self, states, targets):
        """
        Train the network on a batch of data.
        
        Args:
            states: Batch of states
            targets: Target Q-values (computed using Bellman equation)
            
        Returns:
            Training loss
        """
        history = self.model.fit(
            states, 
            targets, 
            epochs=1,  # Single epoch per call
            verbose=0,
            batch_size=len(states)
        )
        return history.history['loss'][0]
    
    def copy_weights_from(self, other_network):
        """
        Copy weights from another network.
        
        This is used to update the target network in DDQN.
        """
        self.model.set_weights(other_network.model.get_weights())
        
    def save(self, filepath):
        """Save the network to disk."""
        self.model.save(filepath)
        
    def load(self, filepath):
        """Load a network from disk."""
        self.model = keras.models.load_model(filepath)


class SimpleDDQNAgent:
    """
    Double Deep Q-Network Agent - The Complete Learning System.
    
    Key Learning Concepts:
    
    1. Double DQN Innovation:
       - Problem: Standard DQN overestimates Q-values
       - Solution: Use two networks with different roles
       - Main network: Selects actions (which action is best?)
       - Target network: Evaluates actions (how good is this action?)
       
    2. Training Process:
       - Collect experience through environment interaction
       - Store experiences in replay buffer
       - Sample random batches for training
       - Update main network using target from target network
       - Periodically update target network
       
    3. Exploration vs Exploitation:
       - Epsilon-greedy: balance between exploring and exploiting
       - Start with high exploration (epsilon=1.0)
       - Gradually reduce exploration as agent learns
    """
    
    def __init__(self, state_size, action_size, learning_rate=0.001):
        """
        Initialize the DDQN agent.
        
        Args:
            state_size (int): Size of state representation
            action_size (int): Number of possible actions
            learning_rate (float): Network learning rate
        """
        self.state_size = state_size
        self.action_size = action_size
        
        # === HYPERPARAMETERS ===
        # These control the learning behavior
        
        # Exploration parameters
        self.epsilon = 1.0          # Start with full exploration
        self.epsilon_min = 0.01     # Minimum exploration rate
        self.epsilon_decay = 0.995  # How fast to reduce exploration
        
        # Learning parameters  
        self.gamma = 0.95          # Discount factor (how much to value future rewards)
        self.learning_rate = learning_rate
        
        # Training parameters
        self.batch_size = 32           # Size of training batches
        self.target_update_freq = 100  # How often to update target network
        self.min_replay_size = 100     # Minimum experiences before training
        
        # Tracking
        self.training_step = 0
        self.total_steps = 0
        
        # === NEURAL NETWORKS ===
        # Two networks for Double DQN
        
        # Main network: Used for action selection and training
        self.main_network = SimpleQNetwork(
            state_size, action_size, learning_rate, "Main-Network"
        )
        
        # Target network: Used for computing target Q-values
        self.target_network = SimpleQNetwork(
            state_size, action_size, learning_rate, "Target-Network"
        )
        
        # Initialize target network with same weights as main network
        self.target_network.copy_weights_from(self.main_network)
        
        # === EXPERIENCE REPLAY ===
        self.replay_buffer = SimpleReplayBuffer(capacity=10000)
        
        print(f"🤖 DDQN Agent initialized!")
        print(f"🎲 Exploration: ε-greedy (start={self.epsilon}, min={self.epsilon_min})")
        print(f"🎯 Discount factor γ: {self.gamma}")
        print(f"📚 Batch size: {self.batch_size}")
        print(f"🔄 Target update frequency: {self.target_update_freq}")
    
    def act(self, state, training=True):
        """
        Select an action using epsilon-greedy policy.
        
        Epsilon-Greedy Strategy:
        - With probability ε: choose random action (explore)
        - With probability 1-ε: choose best known action (exploit)
        
        Why this works:
        - Early learning: High ε ensures exploration of all actions
        - Later learning: Low ε exploits learned knowledge
        - Balances exploration and exploitation automatically
        
        Args:
            state: Current state observation
            training (bool): Whether in training mode (affects exploration)
            
        Returns:
            Selected action (integer)
        """
        self.total_steps += 1
        
        # During training: use epsilon-greedy
        # During testing: always exploit (no exploration)
        if training and random.random() < self.epsilon:
            # 🎲 EXPLORE: Choose random action
            action = random.randint(0, self.action_size - 1)
            action_type = "explore"
        else:
            # 🎯 EXPLOIT: Choose action with highest Q-value
            q_values = self.main_network.predict(state)
            action = np.argmax(q_values[0])
            action_type = "exploit"
        
        # Optional: Print action details for learning
        if training and self.total_steps % 50 == 0:
            q_values = self.main_network.predict(state)
            print(f"Step {self.total_steps}: {action_type} action {action}, "
                  f"Q-values: {q_values[0]:.3f}, ε: {self.epsilon:.3f}")
        
        return action
    
    def remember(self, state, action, reward, next_state, done):
        """
        Store experience in replay buffer.
        
        This is where learning data is collected!
        Each experience contains the full context needed for learning.
        """
        self.replay_buffer.add(state, action, reward, next_state, done)
    
    def replay(self):
        """
        Learn from past experiences using Double DQN algorithm.
        
        Double DQN Learning Process:
        1. Sample random batch from replay buffer
        2. For each experience:
           - Use main network to select best action for next state
           - Use target network to evaluate that action
           - Compute target using Bellman equation
        3. Train main network to predict these targets
        4. Periodically update target network
        
        Returns:
            Training loss (None if not enough experiences)
        """
        # Don't train until we have enough experiences
        if not self.replay_buffer.is_ready(self.min_replay_size):
            return None
        
        # === STEP 1: Sample experiences ===
        states, actions, rewards, next_states, dones = self.replay_buffer.sample(self.batch_size)
        
        # === STEP 2: Get current Q-values ===
        # These are the Q-values our main network currently predicts
        current_q_values = self.main_network.predict(states)
        
        # === STEP 3: Double DQN target computation ===
        # Key innovation: use main network for action selection,
        # target network for action evaluation
        
        # Use main network to select actions for next states
        next_q_main = self.main_network.predict(next_states)
        best_actions = np.argmax(next_q_main, axis=1)
        
        # Use target network to evaluate selected actions
        next_q_target = self.target_network.predict(next_states)
        
        # === STEP 4: Compute target Q-values using Bellman equation ===
        targets = current_q_values.copy()
        
        for i in range(self.batch_size):
            if dones[i]:
                # If episode ended, target is just the immediate reward
                target_value = rewards[i]
            else:
                # Otherwise, use Bellman equation
                # Target = reward + γ * Q_target(next_state, best_action)
                target_value = rewards[i] + self.gamma * next_q_target[i][best_actions[i]]
            
            # Update target for the action that was actually taken
            targets[i][actions[i]] = target_value
        
        # === STEP 5: Train main network ===
        loss = self.main_network.train_on_batch(states, targets)
        
        # === STEP 6: Update target network periodically ===
        self.training_step += 1
        if self.training_step % self.target_update_freq == 0:
            self.target_network.copy_weights_from(self.main_network)
            print(f"🔄 Target network updated at training step {self.training_step}")
        
        # === STEP 7: Decay exploration rate ===
        if self.epsilon > self.epsilon_min:
            self.epsilon *= self.epsilon_decay
        
        return loss
    
    def save(self, filepath):
        """Save the trained agent."""
        self.main_network.save(f"{filepath}_main.keras")
        print(f"💾 Agent saved to {filepath}_main.keras")
    
    def load(self, filepath):
        """Load a trained agent."""
        self.main_network.load(f"{filepath}_main.keras")
        self.target_network.copy_weights_from(self.main_network)
        print(f"📂 Agent loaded from {filepath}_main.keras")
    
    def get_stats(self):
        """Get current training statistics."""
        return {
            'epsilon': self.epsilon,
            'training_steps': self.training_step,
            'buffer_size': len(self.replay_buffer),
            'total_environment_steps': self.total_steps
        }
}


def demo_training(episodes=100, max_steps=3000):
    """
    Demonstration of DDQN training using the simplified components.
    
    This function shows how to use the components together for a complete
    training workflow with reasonable time limits.
    """
    import matplotlib.pyplot as plt
    
    print("🎯 DDQN Components Demo")
    print("="*40)
    
    # Create environment and agent using the components
    env = SimpleGridWorld(size=5)
    agent = SimpleDDQNAgent(state_size=25, action_size=4, learning_rate=0.001)
    
    # Training tracking
    scores = []
    episode_lengths = []
    total_steps = 0
    
    print(f"🚀 Starting training (max {episodes} episodes, {max_steps} total steps)")
    
    for episode in range(episodes):
        state = env.reset()
        episode_reward = 0
        episode_step = 0
        
        while True:
            # Agent action
            action = agent.act(state, training=True)
            
            # Environment step
            next_state, reward, done, info = env.step(action)
            
            # Store experience and train
            agent.remember(state, action, reward, next_state, done)
            loss = agent.replay()
            
            # Update for next iteration
            state = next_state
            episode_reward += reward
            episode_step += 1
            total_steps += 1
            
            # Episode termination
            if done or episode_step > 30:
                break
                
            # Global termination
            if total_steps >= max_steps:
                break
        
        # Track performance
        scores.append(episode_reward)
        episode_lengths.append(episode_step)
        
        # Progress reporting
        if episode % 20 == 0 or episode < 5:
            stats = agent.get_stats()
            print(f"Episode {episode:3d}: Score={episode_reward:6.2f}, "
                  f"Steps={episode_step:2d}, ε={stats['epsilon']:.3f}, "
                  f"Buffer={stats['buffer_size']:4d}")
            
        # Early stopping
        if total_steps >= max_steps:
            print(f"🛑 Stopping: Reached {max_steps} total steps")
            break
            
        recent_scores = scores[-20:] if len(scores) >= 20 else scores
        if len(recent_scores) >= 10 and np.mean(recent_scores) > 7:
            print(f"🎯 Stopping: Agent solving consistently!")
            break
    
    # Results summary
    print(f"\n📊 Training Results:")
    print(f"   Episodes completed: {len(scores)}")
    print(f"   Total steps: {total_steps}")
    print(f"   Average score: {np.mean(scores):.2f}")
    print(f"   Best score: {max(scores):.2f}")
    success_rate = sum(1 for s in scores if s > 5) / len(scores) * 100
    print(f"   Success rate: {success_rate:.1f}%")
    
    # Quick visualization
    try:
        plt.figure(figsize=(12, 4))
        
        plt.subplot(1, 2, 1)
        plt.plot(scores, 'b-', alpha=0.7)
        plt.axhline(y=5, color='g', linestyle='--', alpha=0.7, label='Success threshold')
        plt.title('Episode Scores')
        plt.xlabel('Episode')
        plt.ylabel('Score')
        plt.legend()
        plt.grid(True, alpha=0.3)
        
        plt.subplot(1, 2, 2)
        window = min(10, len(scores))
        running_avg = [np.mean(scores[max(0, i-window+1):i+1]) for i in range(len(scores))]
        plt.plot(running_avg, 'r-', linewidth=2)
        plt.axhline(y=5, color='g', linestyle='--', alpha=0.7, label='Success threshold')
        plt.title(f'Running Average (window={window})')
        plt.xlabel('Episode')
        plt.ylabel('Average Score')
        plt.legend()
        plt.grid(True, alpha=0.3)
        
        plt.tight_layout()
        plt.show()
        
    except Exception as e:
        print(f"⚠️  Could not create plots: {e}")
    
    # Test the agent
    print(f"\n🧪 Testing trained agent...")
    test_env = SimpleGridWorld(size=5)
    test_scores = []
    
    for test_ep in range(3):
        state = test_env.reset()
        test_reward = 0
        test_steps = 0
        
        print(f"\nTest Episode {test_ep + 1}:")
        test_env.render()
        
        while True:
            action = agent.act(state, training=False)  # No exploration
            state, reward, done, _ = test_env.step(action)
            test_reward += reward
            test_steps += 1
            
            action_names = ['Up', 'Right', 'Down', 'Left']
            print(f"  Action: {action_names[action]}, Reward: {reward:.2f}")
            test_env.render()
            
            if done or test_steps > 15:
                break
        
        result = "SUCCESS" if test_reward > 5 else "Failed"
        print(f"  Result: {test_reward:.2f} - {result}")
        test_scores.append(test_reward)
    
    test_success = sum(1 for s in test_scores if s > 5) / len(test_scores) * 100
    print(f"\n🏆 Test Success Rate: {test_success:.0f}%")
    
    return agent, scores


if __name__ == "__main__":
    """
    Run this file directly to see a demonstration of the DDQN components.
    """
    print("🎓 Simple DDQN Components Demonstration")
    print("This shows how to use the educational DDQN components.")
    print("The training will stop automatically after reasonable time limits.")
    print("\nStarting demo...")
    
    try:
        agent, scores = demo_training(episodes=150, max_steps=4000)
        print("\n✅ Demo completed successfully!")
        print("You can now experiment with the components in your own code.")
        
    except KeyboardInterrupt:
        print("\n⏹️  Demo interrupted by user")
        
    except Exception as e:
        print(f"\n❌ Demo failed: {e}")
        import traceback
        traceback.print_exc()
