#!/usr/bin/env python3
"""
Simplified DDQN (Double Deep Q-Network) Implementation for Learning

This is a streamlined version of the DDQN implementation designed for educational purposes.
It focuses on the core concepts of Deep Reinforcement Learning while removing advanced
features to make the code easier to understand and learn from.

Key Learning Concepts Covered:
1. Deep Q-Networks (DQN) - Using neural networks to approximate Q-values
2. Double DQN - Using two networks to reduce overestimation bias
3. Experience Replay - Storing and replaying past experiences for training
4. Target Networks - Using a separate network for stable target computation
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
import pygame
import sys
from collections import deque
import time
import threading
import copy

# Import replay buffer from main framework
from ddqn.replay import ReplayBuffer

# Suppress TensorFlow warnings for cleaner output
import os
os.environ['TF_CPP_MIN_LOG_LEVEL'] = '2'

# Simple GPU configuration for faster training
def configure_simple_gpu():
    """Configure GPU for optimal performance in simple learning scenarios."""
    gpus = tf.config.experimental.list_physical_devices('GPU')
    if gpus:
        try:
            # Enable memory growth to avoid allocation issues
            for gpu in gpus:
                tf.config.experimental.set_memory_growth(gpu, True)
            
            # Set GPU as preferred device
            tf.config.experimental.set_visible_devices(gpus[0], 'GPU')
            print(f"🚀 GPU configured: {gpus[0].name}")
            return True
        except RuntimeError as e:
            print(f"⚠️  GPU configuration failed: {e}")
    else:
        print("💻 No GPU detected, using CPU")
    return False

# Configure GPU at startup
GPU_ENABLED = configure_simple_gpu()


class SimpleGridWorld:
    """
    A simple grid world environment for learning DDQN with partial observability.
    
    The agent (A) starts at position (0,0) and must reach the goal (G) at (4,4).
    There are obstacles (X) that end the episode with negative reward.
    Obstacles are randomly positioned at the start of each episode.
    
    State Representation (Position + Local Observations + Visit History):
    1. Agent position: [agentX, agentY] (2 elements)
    2. Goal position: [goalX, goalY] (2 elements)  
    3. 8 surrounding observations (excluding center where agent is):
       - -1.0 if there is an obstacle or boundary
       - N (0, 1, 2, ...) representing visit count for that position
    Total state size: 2 (agent pos) + 2 (goal pos) + 8 (surrounding obs) = 12
    
    Actions: 0=Up, 1=Right, 2=Down, 3=Left
    
    Reward Structure:
    - +10.0 for reaching the goal
    - -5.0 for hitting an obstacle  
    - -1.0 for hitting boundary
    - -0.01 for each step (to encourage efficiency)
    - -0.1 * visit_count for revisiting previously visited positions
    - +0.0 to +0.4 based on proximity to goal (closer = higher reward)
      * Calculated as: (max_distance - current_distance) / max_distance * 0.4
      * At goal position: +0.4, at furthest corner: +0.0
    """
    
    def __init__(self, size=5, num_obstacles=4):
        """Initialize the grid world environment."""
        self.size = size
        self.start_pos = (0, 0)
        self.goal_pos = (size-1, size-1)
        self.num_obstacles = num_obstacles
        
        # Generate random obstacle positions
        self.obstacles = self._generate_random_obstacles()
        
        # Current state
        self.current_pos = self.start_pos
        self.done = False
        
        # Visit tracking for reward shaping
        self.visit_count = {}  # Dictionary to track visit counts for each position
        self.visit_count[self.start_pos] = 1  # Start position is visited once
        
        # Pygame setup for visualization
        pygame.init()
        self.cell_size = 80
        self.window_size = self.size * self.cell_size
        self.screen = pygame.display.set_mode((self.window_size, self.window_size))
        pygame.display.set_caption("DDQN GridWorld")
        self.clock = pygame.time.Clock()
        
        # Colors
        self.colors = {
            'white': (255, 255, 255),
            'black': (0, 0, 0),
            'blue': (0, 100, 255),      # Agent
            'green': (0, 255, 0),       # Goal
            'red': (255, 0, 0),         # Obstacles
            'gray': (128, 128, 128),    # Grid lines
            'light_blue': (173, 216, 230)  # Background
        }
        
        print("🌍 SimpleGridWorld Environment Created!")
        print(f"📍 Start: {self.start_pos}, Goal: {self.goal_pos}")
        print(f"🚧 Obstacles: {self.obstacles}")
        print("🎮 Pygame window opened for visualization")
        self.render()
    
    def _generate_random_obstacles(self):
        """
        Generate random obstacle positions for the current episode.
        
        Obstacles are placed randomly but never at start or goal positions.
        
        Returns:
            set: Set of (row, col) tuples representing obstacle positions
        """
        obstacles = set()
        forbidden_positions = {self.start_pos, self.goal_pos}
        
        # Get all valid positions (excluding start and goal)
        all_positions = []
        for row in range(self.size):
            for col in range(self.size):
                pos = (row, col)
                if pos not in forbidden_positions:
                    all_positions.append(pos)
        
        # Randomly select obstacle positions
        import random
        if len(all_positions) >= self.num_obstacles:
            selected_obstacles = random.sample(all_positions, self.num_obstacles)
            obstacles = set(selected_obstacles)
        else:
            # If grid is too small, use all available positions
            obstacles = set(all_positions)
        
        return obstacles

    def reset(self):
        """Reset environment to starting state and randomize obstacles."""
        self.current_pos = self.start_pos
        self.done = False
        # Generate new random obstacles for this episode
        self.obstacles = self._generate_random_obstacles()
        # Reset visit tracking
        self.visit_count = {}
        self.visit_count[self.start_pos] = 1  # Start position is visited once
        # print(f"🔄 Episode reset! New obstacles: {self.obstacles}")
        return self._get_state()
    
    def step(self, action):
        """
        Take an action in the environment.
        
        Args:
            action (int): 0=Up, 1=Right, 2=Down, 3=Left
            
        Returns:
            tuple: (next_state, reward, done, info)
        """
        if self.done:
            return self._get_state(), 0, True, {}
        
        # Store previous position for distance calculation
        prev_pos = self.current_pos
        
        # Define action effects
        actions = {0: (-1, 0), 1: (0, 1), 2: (1, 0), 3: (0, -1)}
        dy, dx = actions[action]
        
        # Calculate new position
        new_y = self.current_pos[0] + dy
        new_x = self.current_pos[1] + dx
        new_pos = (new_y, new_x)
        
        # Calculate Manhattan distance to goal for reward shaping
        def manhattan_distance(pos1, pos2):
            return abs(pos1[0] - pos2[0]) + abs(pos1[1] - pos2[1])
        
        prev_distance = manhattan_distance(prev_pos, self.goal_pos)
        
        # Check boundaries
        if new_y < 0 or new_y >= self.size or new_x < 0 or new_x >= self.size:
            reward = -1.0  # Penalty for hitting boundary
            # Stay in current position, so distance reward is 0
            distance_reward = 0
        else:
            self.current_pos = new_pos
            new_distance = manhattan_distance(new_pos, self.goal_pos)
            
            # Update visit count for the new position
            if new_pos not in self.visit_count:
                self.visit_count[new_pos] = 0       

            # Visit penalty: penalize revisiting locations
            visit_penalty = -0.1 * (self.visit_count[new_pos] ** 2)  # No penalty for first visit

            self.visit_count[new_pos] += 1
            
            # Distance-based reward: higher reward for being closer to goal
            # Maximum distance in 5x5 grid is 8 (from (0,0) to (4,4))
            max_distance = (self.size - 1) + (self.size - 1)  # 8 for 5x5 grid
            
            # Inverse distance reward: closer = higher reward
            # Scale from 0 to 1, where 1 is at goal, 0 is furthest away
            distance_reward = (max_distance - new_distance) / max_distance * 0.4
            if new_distance > prev_distance:
                distance_reward = -0.05  # Small penalty for moving away from goal
            
            # Calculate main reward based on new position
            if new_pos == self.goal_pos:
                reward = 10.0  # Big reward for reaching goal!
                self.done = True
                print("🎉 Goal reached!")
            elif new_pos in self.obstacles:
                reward = -5.0  # Penalty for hitting obstacle
                self.done = True
                print("💥 Hit obstacle!")
            else:
                reward = -0.01  # Small penalty to encourage efficiency
            
            # Add distance reward and visit penalty to main reward
            reward += distance_reward + visit_penalty
        
        return self._get_state(), reward, self.done, {}
    
    def _get_state(self):
        """
        Convert environment to state representation with position and visit history.
        
        State format: [agentX, agentY, goalX, goalY, 8 surrounding observations]
        - Agent and goal positions are normalized to [0, 1] range
        - 8 surrounding observations (excluding center where agent is):
          * -1.0 if there is an obstacle or boundary
          * Visit count (0, 1, 2, ...) for that position
        
        Returns:
            np.array: State vector of size 12
        """
        agent_row, agent_col = self.current_pos
        goal_row, goal_col = self.goal_pos
        
        # Normalize positions to [0, 1] range
        state = [
            agent_col / (self.size - 1),  # agentX (normalized)
            agent_row / (self.size - 1),  # agentY (normalized) 
            goal_col / (self.size - 1),   # goalX (normalized)
            goal_row / (self.size - 1)    # goalY (normalized)
        ]
        
        # 8 surrounding observations (3x3 grid excluding center)
        # Order: Top-left, Top, Top-right, Left, Right, Bottom-left, Bottom, Bottom-right
        offsets = [(-1, -1), (-1, 0), (-1, 1), (0, -1), (0, 1), (1, -1), (1, 0), (1, 1)]
        
        for dy, dx in offsets:
            world_row = agent_row + dy
            world_col = agent_col + dx
            world_pos = (world_row, world_col)
            
            # Check if position is within bounds
            if 0 <= world_row < self.size and 0 <= world_col < self.size:
                # Check if there's an obstacle at this position
                if world_pos in self.obstacles:
                    observation = -1.0  # Obstacle
                else:
                    # Get visit count for this position (0 if never visited)
                    visit_count = self.visit_count.get(world_pos, 0)
                    observation = float(visit_count)
            else:
                # Out of bounds - treat as obstacle
                observation = -1.0
            
            state.append(observation)
        
        return np.array(state, dtype=np.float32)
    
    def render(self, episode_info=None):
        """Display the current state of the grid world using pygame."""
        # Handle pygame events to prevent window from freezing
        for event in pygame.event.get():
            if event.type == pygame.QUIT:
                pygame.quit()
                sys.exit()
        
        # Fill background
        self.screen.fill(self.colors['light_blue'])
        
        # Draw grid
        for x in range(0, self.window_size + 1, self.cell_size):
            pygame.draw.line(self.screen, self.colors['gray'], (x, 0), (x, self.window_size))
        for y in range(0, self.window_size + 1, self.cell_size):
            pygame.draw.line(self.screen, self.colors['gray'], (0, y), (self.window_size, y))
        
        # Draw obstacles
        for obs_y, obs_x in self.obstacles:
            rect = pygame.Rect(obs_x * self.cell_size, obs_y * self.cell_size, 
                             self.cell_size, self.cell_size)
            pygame.draw.rect(self.screen, self.colors['red'], rect)
            # Add 'X' text
            font = pygame.font.Font(None, 48)
            text = font.render('X', True, self.colors['white'])
            text_rect = text.get_rect(center=rect.center)
            self.screen.blit(text, text_rect)
        
        # Draw goal
        goal_rect = pygame.Rect(self.goal_pos[1] * self.cell_size, self.goal_pos[0] * self.cell_size,
                               self.cell_size, self.cell_size)
        pygame.draw.rect(self.screen, self.colors['green'], goal_rect)
        # Add 'G' text
        font = pygame.font.Font(None, 48)
        text = font.render('G', True, self.colors['white'])
        text_rect = text.get_rect(center=goal_rect.center)
        self.screen.blit(text, text_rect)
        
        # Draw agent
        agent_rect = pygame.Rect(self.current_pos[1] * self.cell_size, self.current_pos[0] * self.cell_size,
                                self.cell_size, self.cell_size)
        pygame.draw.rect(self.screen, self.colors['blue'], agent_rect)
        # Add 'A' text
        font = pygame.font.Font(None, 48)
        text = font.render('A', True, self.colors['white'])
        text_rect = text.get_rect(center=agent_rect.center)
        self.screen.blit(text, text_rect)
        
        # Draw episode information if provided
        if episode_info:
            info_font = pygame.font.Font(None, 24)
            title_font = pygame.font.Font(None, 32)
            
            # Create info panel area (right side of the grid)
            info_x = self.window_size + 10
            # Expand window if needed
            total_width = self.window_size + 300
            if self.screen.get_width() < total_width:
                self.screen = pygame.display.set_mode((total_width, self.window_size))
            
            # Fill info background
            info_rect = pygame.Rect(info_x, 0, 290, self.window_size)
            pygame.draw.rect(self.screen, self.colors['white'], info_rect)
            pygame.draw.rect(self.screen, self.colors['black'], info_rect, 2)
            
            # Draw title
            title = title_font.render("Episode Info", True, self.colors['black'])
            self.screen.blit(title, (info_x + 10, 10))
            
            # Draw episode information
            y_offset = 50
            info_items = [
                f"Episode: {episode_info.get('episode', 'N/A')}",
                f"Step: {episode_info.get('step', 'N/A')}",
                f"Reward: {episode_info.get('total_reward', 0):.2f}",
                f"Epsilon: {episode_info.get('epsilon', 0):.3f}",
                f"Buffer: {episode_info.get('buffer_size', 0)}",
                f"Success: {episode_info.get('successful_episodes', 0)}",
                f"Visits: {len(self.visit_count)}",
                "",
                f"Recent Loss: {episode_info.get('loss', 'N/A'):.4f}" if isinstance(episode_info.get('loss', 0), (int, float)) else f"Loss: {episode_info.get('loss', 'N/A')}",
                "",
                f"Action: {episode_info.get('last_action', 'None')}",
                "",
            ]
            
            for item in info_items:
                if item:  # Skip empty strings
                    text = info_font.render(item, True, self.colors['black'])
                    self.screen.blit(text, (info_x + 10, y_offset))
                y_offset += 25
            
            # Draw result/status with appropriate color
            result = episode_info.get('result', 'Training...')
            if 'SUCCESS' in result or 'GOAL' in result:
                result_color = self.colors['green']
            elif 'FAILED' in result or 'Failed' in result:
                result_color = self.colors['red']
            else:
                result_color = self.colors['blue']
            
            result_text = info_font.render(result, True, result_color)
            self.screen.blit(result_text, (info_x + 10, y_offset))
        
        # Update display
        pygame.display.flip()
        self.clock.tick(60)  # 60 FPS
    
    def close(self):
        """Close the pygame window."""
        pygame.quit()



class SimpleDQNNetwork:
    """
    A Dense Dueling Deep Q-Network for learning state-action values.
    
    This neural network takes a local state view as input and outputs Q-values for all actions.
    Uses a dueling architecture with separate value and advantage streams, plus batch normalization
    and dropout for improved training stability and generalization.
    
    Architecture inspired by the main DDQN framework:
    - Dense layers with batch normalization and dropout
    - Dueling architecture: V(s) + A(s,a) - mean(A(s,a))
    - Suitable for vector/tabular state representations
    
    The state contains local obstacle and goal visibility information in a 3x3 area around the agent.
    The Q-value represents the expected future reward for taking an action in a state.
    """
    
    def __init__(self, state_size, action_size, learning_rate=0.001, dueling=True, hidden_layers=[128, 64]):
        """
        Initialize the DQN with dueling architecture.
        
        Args:
            state_size (int): Size of the state space
            action_size (int): Number of possible actions
            learning_rate (float): Learning rate for training
            dueling (bool): Whether to use dueling architecture
            hidden_layers (list): List of hidden layer sizes
        """
        self.state_size = state_size
        self.action_size = action_size
        self.learning_rate = learning_rate
        self.dueling = dueling
        self.hidden_layers = hidden_layers
        
        # Build the neural network
        self.model = self._build_model()
        print(f"🧮 Dense Dueling DQN Network created!")
        print(f"📊 State size: {state_size}, Action size: {action_size}")
        print(f"🎯 Learning rate: {learning_rate}")
        print(f"🔀 Dueling architecture: {dueling}")
        print(f"🏗️  Hidden layers: {hidden_layers}")
        print(f"📦 Total parameters: {self.model.count_params():,}")
        if GPU_ENABLED:
            print(f"🚀 Network will use GPU acceleration")
        else:
            print(f"💻 Network using CPU")
    
    def _build_model(self):
        """
        Build the neural network architecture with dueling streams.
        
        Architecture (inspired by ddqn/network.py):
        - Input layer: state_size neurons (local view: obstacles + goal visibility)
        - Hidden layers with batch normalization and dropout
        - Dueling streams:
          * Value stream: V(s) - estimates value of being in state s
          * Advantage stream: A(s,a) - estimates advantage of each action
        - Output: Q(s,a) = V(s) + A(s,a) - mean(A(s,a))
        """
        # Input layer
        inputs = keras.Input(shape=(self.state_size,))
        x = inputs
        
        # Hidden layers with batch normalization and dropout
        for units in self.hidden_layers:
            x = keras.layers.Dense(units, activation='relu')(x)
            # x = keras.layers.BatchNormalization()(x)
            # x = keras.layers.Dropout(0.2)(x)
        
        if self.dueling:
            # Dueling architecture - separate value and advantage streams
            
            # Value stream: estimates V(s)
            value_stream = keras.layers.Dense(128, activation='relu')(x)
            # value_stream = keras.layers.BatchNormalization()(value_stream)
            # value_stream = keras.layers.Dropout(0.1)(value_stream)
            value_stream = keras.layers.Dense(1, name='value')(value_stream)
            
            # Advantage stream: estimates A(s,a) 
            advantage_stream = keras.layers.Dense(128, activation='relu')(x)
            # advantage_stream = keras.layers.BatchNormalization()(advantage_stream)
            # advantage_stream = keras.layers.Dropout(0.1)(advantage_stream)
            advantage_stream = keras.layers.Dense(self.action_size, name='advantage')(advantage_stream)
            
            # Combine streams: Q(s,a) = V(s) + (A(s,a) - mean(A(s,a)))
            # This forces the advantage function to have zero advantage at the mean action
            advantage_mean = keras.layers.Lambda(
                lambda x: tf.reduce_mean(x, axis=1, keepdims=True)
            )(advantage_stream)
            
            outputs = keras.layers.Add()([
                value_stream, 
                keras.layers.Subtract()([advantage_stream, advantage_mean])
            ])
        else:
            # Standard DQN architecture
            outputs = keras.layers.Dense(self.action_size, activation='linear', name='q_values')(x)
        
        model = keras.Model(inputs=inputs, outputs=outputs)
        
        # Compile the model with Mean Squared Error loss
        model.compile(
            optimizer=keras.optimizers.Adam(learning_rate=self.learning_rate),
            loss=tf.keras.losses.Huber(),  # Huber loss for regression
            metrics=['mae'],  # Track mean absolute error as well
            run_eagerly=False  # Ensure graph mode for better GPU performance
        )
        
        return model
    
    def predict(self, state):
        """
        Predict Q-values for a given state.
        
        Args:
            state: Input state
            
        Returns:
            Q-values for all actions
        """
        # Ensure state is in correct shape (batch_size, state_size)
        if len(state.shape) == 1:
            state = state.reshape(1, -1)
        return self.model.predict(state, verbose=0)
    
    def train(self, states, targets):
        """
        Train the network on a batch of states and target Q-values.
        
        Args:
            states: Batch of states
            targets: Target Q-values
            
        Returns:
            Training loss
        """
        # Use fit instead of train_on_batch for better GPU utilization
        history = self.model.fit(
            states, 
            targets, 
            epochs=1,
            verbose=0,
            batch_size=len(states)  # Process entire batch at once
        )
        return history.history['loss'][0]
    
    def copy_weights_from(self, other_network):
        """Copy weights from another network (hard update)."""
        self.model.set_weights(other_network.model.get_weights())
    
    def soft_update_from(self, other_network, tau):
        """
        Soft update of network weights using tau parameter.
        
        Args:
            other_network: Source network to copy weights from
            tau (float): Soft update parameter (0 < tau <= 1)
                        tau = 1 is equivalent to hard copy
                        tau = 0.001 means 0.1% of source weights are copied
        """
        target_weights = self.model.get_weights()
        source_weights = other_network.model.get_weights()
        
        # Soft update: target = (1 - tau) * target + tau * source
        updated_weights = []
        for target_weight, source_weight in zip(target_weights, source_weights):
            updated_weight = (1 - tau) * target_weight + tau * source_weight
            updated_weights.append(updated_weight)
        
        self.model.set_weights(updated_weights)
        

class SimpleDDQNAgent:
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
    
    def __init__(self, state_size, action_size, learning_rate=0.001, grid_size=5):
        """
        Initialize the DDQN agent.
        
        Args:
            state_size (int): Size of the state space
            action_size (int): Number of possible actions
            learning_rate (float): Learning rate for neural networks
            grid_size (int): Size of the grid world (for boundary checking)
        """
        self.state_size = state_size
        self.action_size = action_size
        self.grid_size = grid_size
        
        # Hyperparameters
        self.epsilon = 1.0          # Exploration rate (start with full exploration)
        self.epsilon_min = 0.01     # Minimum exploration rate
        self.epsilon_decay = 0.995   # More aggressive decay since it only happens on success
        self.gamma = 0.95          # Discount factor for future rewards
        self.batch_size = 32       # Smaller batch size for simple environment
        self.target_update_freq = 100  # Less frequent target updates for stability
        self.tau = 0.001           # Soft update parameter for target network (τ)
        self.train_frequency = 3   # Train every N steps to speed up learning
        
        # Training tracking
        self.training_step = 0
        self.step_count = 0        # Count all environment steps
        
        # Neural networks - using dense dueling architecture
        self.main_network = SimpleDQNNetwork(
            state_size, 
            action_size, 
            learning_rate,
            dueling=True,
            hidden_layers=[128, 64]  # Larger networks for better learning
        )
        self.target_network = SimpleDQNNetwork(
            state_size, 
            action_size, 
            learning_rate,
            dueling=True,
            hidden_layers=[128, 64]  # Same architecture for target network
        )
        
        # Initialize target network with same weights as main network
        self.target_network.copy_weights_from(self.main_network)
        
        # Experience replay buffer (smaller capacity for simple environment)
        self.replay_buffer = ReplayBuffer(capacity=2000, prioritized=True)
        
        print("🤖 DDQN Agent created!")
        print(f"🎲 Initial epsilon: {self.epsilon}")
        print(f"🎯 Gamma (discount): {self.gamma}")
        print(f"📦 Batch size: {self.batch_size}")
        print(f"🧠 Replay Buffer: capacity={self.replay_buffer.capacity}, prioritized={self.replay_buffer.prioritized}")
        print(f"🔧 Tau (soft update): {self.tau}")
        print(f"🔄 Target update frequency: {self.target_update_freq}")
        print(f"⚡ Train frequency: every {self.train_frequency} steps")
    
    def act(self, state, training=True):
        """
        Choose an action using epsilon-greedy policy with boundary-aware action selection.
        
        The agent extracts its position from the state and only considers valid actions
        that don't lead to boundary violations. This prevents the agent from attempting
        moves that would result in hitting walls.
        
        Args:
            state: Current state observation [agentX, agentY, goalX, goalY, 8 surrounding obs]
            training (bool): Whether in training mode (affects exploration)
            
        Returns:
            Selected action (boundary-aware)
        """
        # Extract agent position from state (denormalized)
        agent_x = int(state[0] * (self.grid_size - 1))  # agentX (denormalized)
        agent_y = int(state[1] * (self.grid_size - 1))  # agentY (denormalized)
        
        # Define valid actions based on current position
        # Actions: 0=Up, 1=Right, 2=Down, 3=Left
        valid_actions = []
        
        # Check each action for boundary violations
        if agent_y > 0:  # Can move up
            valid_actions.append(0)
        if agent_x < self.grid_size - 1:  # Can move right
            valid_actions.append(1)
        if agent_y < self.grid_size - 1:  # Can move down
            valid_actions.append(2)
        if agent_x > 0:  # Can move left
            valid_actions.append(3)
        
        # If no valid actions (shouldn't happen), allow all actions as fallback
        if not valid_actions:
            valid_actions = list(range(self.action_size))
        
        # Epsilon-greedy action selection from valid actions only
        if training and random.random() < self.epsilon:
            # Explore: choose random valid action
            action = random.choice(valid_actions)
        else:
            # Exploit: choose valid action with highest Q-value
            q_values = self.main_network.predict(state)
            
            # Mask invalid actions by setting their Q-values to very low values
            masked_q_values = q_values[0].copy()
            for i in range(self.action_size):
                if i not in valid_actions:
                    masked_q_values[i] = -np.inf
            
            action = np.argmax(masked_q_values)
        
        return action
    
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
        
        # Increment step counter
        self.step_count += 1
        
        # Only train every N steps for faster learning
        if self.step_count % self.train_frequency != 0:
            return None
        
        # Sample batch from replay buffer
        sample_result = self.replay_buffer.sample(self.batch_size)
        states, actions, rewards, next_states, dones, weights, indices = sample_result
        
        # Note: For non-prioritized replay, weights and indices are None
        
        # Get current Q-values from main network
        current_q_values = self.main_network.predict(states)
        
        # Double DQN: Use main network to select actions, target network to evaluate
        next_q_values_main = self.main_network.predict(next_states)  # Action selection
        next_q_values_target = self.target_network.predict(next_states)  # Action evaluation
        
        # Compute target Q-values
        targets = current_q_values.copy()
        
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
        
        # Train the main network
        loss = self.main_network.train(states, targets)
        
        # Soft update target network every training step with tau
        self.target_network.soft_update_from(self.main_network, self.tau)
        
        # Also do periodic hard updates for stability (optional, but can help)
        self.training_step += 1
        if self.training_step % self.target_update_freq == 0:
            print(f"🔄 Hard target network update at step {self.training_step} (soft updates happen every step with τ={self.tau})")
            self.target_network.copy_weights_from(self.main_network)
        
        # Note: Epsilon decay now only happens when reaching the goal
        
        return loss
    
    def update_epsilon_on_success(self):
        """
        Update epsilon only when the agent successfully reaches the goal.
        This ensures exploration is only reduced when the agent demonstrates learning.
        """
        if self.epsilon > self.epsilon_min:
            self.epsilon *= self.epsilon_decay


def _run_single_demonstration(env, agent, episode_prefix="Demo", mode="standard", max_steps=15, step_delay=0.15, final_delay=2.0):
    """
    Core demonstration logic that can be used by both single and parallel demonstrations.
    
    Args:
        env: The environment to run demonstration in
        agent: The trained agent
        episode_prefix: Prefix for episode display name
        mode: "standard" or "live" for different display styles
        max_steps: Maximum steps before ending demo
        step_delay: Delay between steps in seconds
        final_delay: Delay after final result in seconds
        
    Returns:
        Tuple of (total_reward, demo_steps, success)
    """
    # Reset environment for demonstration
    state = env.reset()
    total_reward = 0
    demo_steps = 0
    
    # Configure display based on mode
    if mode == "live":
        emoji_prefix = "🎬 LIVE"
        action_prefix = "🎬 LIVE"
        success_emoji = "🎯 LIVE"
    else:
        emoji_prefix = ""
        action_prefix = ""
        success_emoji = ""
    
    # Show initial state
    episode_info = {
        'episode': episode_prefix,
        'step': 0,
        'total_reward': 0.0,
        'last_action': f'{emoji_prefix} Starting Demo'.strip(),
        'epsilon': agent.epsilon,
        'loss': 0.0,
        'buffer_size': len(agent.replay_buffer),
        'successful_episodes': 0,  # Will be updated by caller if needed
        'result': f'{emoji_prefix}: Demonstrating current policy...'.strip()
    }
    env.render(episode_info)
    time.sleep(step_delay * 5 if mode == "standard" else step_delay * 4)  # Longer pause to see start
    
    # Run demonstration episode
    while demo_steps < max_steps:
        # Agent acts greedily (no exploration for demonstration)
        action = agent.act(state, training=False)
        actions_names = ['Up', 'Right', 'Down', 'Left']
        
        # Take action
        state, reward, done, _ = env.step(action)
        total_reward += reward
        demo_steps += 1
        
        # Show result of action
        if done and reward > 5:
            result_text = f'{success_emoji} Step {demo_steps}: GOAL REACHED! (+{reward:.1f})'.strip()
        elif done:
            result_text = f'{action_prefix} Step {demo_steps}: Episode ended ({reward:.1f})'.strip()
        else:
            result_text = f'{action_prefix} Step {demo_steps}: {actions_names[action]}'.strip()
        
        episode_info.update({
            'step': demo_steps,
            'total_reward': total_reward,
            'last_action': actions_names[action],
            'result': result_text
        })
        env.render(episode_info)
        time.sleep(step_delay)
        
        if done:
            break
    
    # Show final result
    success = total_reward > 5
    if mode == "live":
        final_result = f"🎬 LIVE Demo Complete! Score: {total_reward:.2f} - {'✅ SUCCESS!' if success else '❌ Failed'}"
    else:
        final_result = f"Demo Complete! Score: {total_reward:.2f} - {'SUCCESS!' if success else 'Failed'}"
    
    episode_info.update({
        'result': final_result
    })
    env.render(episode_info)
    time.sleep(final_delay)
    
    return total_reward, demo_steps, success


def demonstrate_agent(env, agent, episode_number, successful_episodes, losses):
    """
    Demonstrate the currently trained agent playing through one episode.
    
    Args:
        env: The environment (already initialized)
        agent: The trained agent
        episode_number: Current training episode number
        successful_episodes: Number of successful episodes so far
        losses: List of training losses
    """
    print(f"🎯 Offline Demonstrating agent performance after {episode_number} training episodes...")
    
    # Use the shared demonstration logic
    total_reward, demo_steps, success = _run_single_demonstration(
        env, 
        agent, 
        episode_prefix=f"Demo after Ep {episode_number}",
        mode="standard",
        max_steps=15,
        step_delay=0.15,
        final_delay=2.0
    )
    
    print(f"📊 Demo Result: {total_reward:.2f} in {demo_steps} steps - {'✅ SUCCESS' if success else '❌ FAILED'}")
    print("🔄 Resuming training...\n")


def parallel_demonstrate_agent(agent_ref, training_status):
    """
    Continuously demonstrate the agent's current policy in a separate thread during training.
    Runs demos back-to-back without delay, always using the most current network.
    
    Args:
        agent_ref: Dictionary containing 'agent' reference and 'episode' counter
        training_status: Dictionary with 'running' flag to control the demo loop
    """
    print("🎬 Starting continuous parallel demonstration thread...")
    
    # Create a separate environment for demonstrations
    demo_env = SimpleGridWorld()
    demo_count = 0
    
    while training_status['running']:
        try:
            # Get current agent and episode info
            current_agent = agent_ref['agent']
            current_episode = agent_ref['episode']
            
            if current_agent is None:
                # Wait a bit if no agent available yet
                time.sleep(0.5)
                continue
            
            demo_count += 1
            print(f"\n🎬 [DEMO #{demo_count}] Running continuous demo (Training Ep {current_episode})...")
            
            # Use the shared demonstration logic with live mode
            # Faster step delay for continuous demos
            total_reward, demo_steps, success = _run_single_demonstration(
                demo_env,
                current_agent,
                episode_prefix=f"LIVE Demo #{demo_count} (Ep {current_episode})",
                mode="live",
                max_steps=20,
                step_delay=0.15,  # Faster demos for continuous play
                final_delay=0.8   # Shorter pause between demos
            )
            
            print(f"🎬 [DEMO #{demo_count}] Training Ep {current_episode}: {total_reward:.2f} in {demo_steps} steps - {'✅' if success else '❌'}")
            
            # Brief check if training is still running before starting next demo
            if not training_status['running']:
                break
            
        except Exception as e:
            print(f"🚫 [DEMO] Error in demonstration: {e}")
            time.sleep(1.0)  # Wait before retrying
    
    # Close demo environment
    demo_env.close()
    print(f"🎬 Continuous parallel demonstration thread stopped after {demo_count} demos.")


def train_ddqn_agent(episodes=500, render_frequency=20, enable_parallel_demo=True):
    """
    Train a DDQN agent on the SimpleGridWorld environment with optional parallel demonstration.
    
    Args:
        episodes (int): Maximum number of episodes to train for
        render_frequency (int): How often to render the environment
        enable_parallel_demo (bool): Whether to run parallel demonstrations during training
        
    Returns:
        Tuple of (agent, training_scores, training_losses)
    """
    print("🚀 Starting DDQN Training!")
    print(f"📊 Max Episodes: {episodes}")
    print(f"🎬 Parallel Demo: {'Enabled' if enable_parallel_demo else 'Disabled'}")
    print("="*50)
    
    # Create environment and agent
    env = SimpleGridWorld()
    state_size = 12  # New state: 2 (agent pos) + 2 (goal pos) + 8 (surrounding obs)
    agent = SimpleDDQNAgent(state_size=state_size, action_size=4, learning_rate=0.003, grid_size=env.size)  # Higher learning rate for faster learning
    
    # Training tracking
    scores = []
    losses = []
    running_score = 0
    total_steps = 0
    successful_episodes = 0
    
    # Setup for parallel demonstration
    demo_thread = None
    if enable_parallel_demo:
        # Shared references for the demo thread
        agent_ref = {'agent': agent, 'episode': 0}
        training_status = {'running': True, 'successful_episodes': successful_episodes}
        
        # Start the continuous parallel demonstration thread
        demo_thread = threading.Thread(
            target=parallel_demonstrate_agent,
            args=(agent_ref, training_status),  # No demo interval - runs continuously
            daemon=True
        )
        demo_thread.start()
        print("🎬 Continuous parallel demonstration thread started!")
    
    # Training loop with multiple stopping conditions
    start_time = time.time()
    for episode in range(episodes):
        episode_start = time.time()
        state = env.reset()
        total_reward = 0
        episode_steps = 0
        
        # Episode loop (normal training without animation)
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

        # Demonstrate trained agent every 50th episode (less frequent with parallel demo)
        if episode % 50 == 0 and episode > 0 and not enable_parallel_demo:
            print(f"\n🎮 Demonstrating trained agent after episode {episode}...")
            demonstrate_agent(env, agent, episode, successful_episodes, losses)
        
        # Early stopping condition (less aggressive)
        # Stop if agent consistently solves the environment
        if episode > 100 and successful_episodes / (episode + 1) > 0.8:
            print(f"\n🎯 Stopping: Agent consistently solving environment!")
            print(f"   Success rate: {successful_episodes/(episode+1)*100:.1f}%")
            break
    
    # Stop parallel demonstration thread if running
    if enable_parallel_demo and demo_thread:
        print("🎬 Stopping parallel demonstration...")
        training_status['running'] = False
        demo_thread.join(timeout=5.0)  # Wait up to 5 seconds for thread to finish
        print("🎬 Parallel demonstration stopped.")
    
    print(f"\n🎉 Training completed!")
    print(f"📊 Total Episodes: {episode + 1}")
    print(f"⏱️  Total Steps: {total_steps}")
    print(f"🏆 Success Rate: {successful_episodes/(episode+1)*100:.1f}%")
    
    # Close the training environment
    env.close()
    
    return agent, scores, losses


def create_pygame_plots(scores, losses):
    """
    Create interactive pygame visualization of training results.
    
    Args:
        scores: List of episode scores
        losses: List of training losses
    """
    if not scores:
        print("⚠️  No training data to visualize!")
        return
    
    # Initialize pygame for plotting
    pygame.init()
    
    # Plot window settings
    plot_width = 1200
    plot_height = 600
    plot_screen = pygame.display.set_mode((plot_width, plot_height))
    pygame.display.set_caption("DDQN Training Results")
    
    # Colors for plots
    colors = {
        'background': (240, 240, 240),
        'white': (255, 255, 255),
        'black': (0, 0, 0),
        'blue': (0, 100, 255),
        'red': (255, 50, 50),
        'green': (0, 200, 0),
        'orange': (255, 165, 0),
        'gray': (128, 128, 128)
    }
    
    # Font for text
    font = pygame.font.Font(None, 24)
    title_font = pygame.font.Font(None, 32)
    
    clock = pygame.time.Clock()
    running = True
    
    # Calculate plot areas
    plot1_rect = pygame.Rect(50, 50, 500, 250)  # Episode scores
    plot2_rect = pygame.Rect(600, 50, 500, 250)  # Running average
    plot3_rect = pygame.Rect(50, 350, 500, 200) if losses else None  # Losses
    
    # Calculate running average
    running_avg = []
    window_size = min(10, len(scores))
    for i in range(len(scores)):
        start_idx = max(0, i - window_size + 1)
        running_avg.append(np.mean(scores[start_idx:i+1]))
    
    def draw_plot(screen, rect, data, title, color, y_label="Value"):
        """Draw a simple line plot."""
        # Draw background
        pygame.draw.rect(screen, colors['white'], rect)
        pygame.draw.rect(screen, colors['black'], rect, 2)
        
        # Draw title
        title_text = title_font.render(title, True, colors['black'])
        title_rect = title_text.get_rect(centerx=rect.centerx, y=rect.y - 30)
        screen.blit(title_text, title_rect)
        
        if not data:
            return
        
        # Calculate scaling
        min_val = min(data)
        max_val = max(data)
        val_range = max_val - min_val if max_val != min_val else 1
        
        # Draw axes
        pygame.draw.line(screen, colors['black'], 
                        (rect.left + 30, rect.bottom - 30), 
                        (rect.right - 10, rect.bottom - 30), 2)  # X-axis
        pygame.draw.line(screen, colors['black'], 
                        (rect.left + 30, rect.top + 10), 
                        (rect.left + 30, rect.bottom - 30), 2)  # Y-axis
        
        # Draw data points
        plot_width = rect.width - 50
        plot_height = rect.height - 50
        
        if len(data) > 1:
            points = []
            for i, value in enumerate(data):
                x = rect.left + 30 + (i * plot_width) // (len(data) - 1)
                y = rect.bottom - 30 - int(((value - min_val) / val_range) * plot_height)
                points.append((x, y))
            
            # Draw line
            if len(points) > 1:
                pygame.draw.lines(screen, color, False, points, 2)
            
            # Draw success threshold line for scores
            if "Score" in title:
                threshold_y = rect.bottom - 30 - int(((5 - min_val) / val_range) * plot_height)
                if rect.top < threshold_y < rect.bottom:
                    pygame.draw.line(screen, colors['green'], 
                                   (rect.left + 30, threshold_y), 
                                   (rect.right - 10, threshold_y), 1)
        
        # Draw labels
        y_label_text = font.render(y_label, True, colors['black'])
        screen.blit(y_label_text, (rect.left + 5, rect.top + 10))
        
        # Draw values
        min_text = font.render(f"{min_val:.2f}", True, colors['black'])
        max_text = font.render(f"{max_val:.2f}", True, colors['black'])
        screen.blit(min_text, (rect.left + 35, rect.bottom - 25))
        screen.blit(max_text, (rect.left + 35, rect.top + 15))
    
    while running:
        for event in pygame.event.get():
            if event.type == pygame.QUIT:
                running = False
            elif event.type == pygame.KEYDOWN:
                if event.key == pygame.K_ESCAPE or event.key == pygame.K_q:
                    running = False
        
        # Fill background
        plot_screen.fill(colors['background'])
        
        # Draw plots
        draw_plot(plot_screen, plot1_rect, scores, "Episode Scores", colors['blue'], "Score")
        draw_plot(plot_screen, plot2_rect, running_avg, f"Running Average (window={window_size})", colors['red'], "Avg Score")
        
        if losses and plot3_rect:
            # Smooth losses for better visualization
            smooth_losses = losses
            if len(losses) > 50:
                smooth_losses = []
                window = 20
                for i in range(len(losses)):
                    start_idx = max(0, i - window + 1)
                    smooth_losses.append(np.mean(losses[start_idx:i+1]))
            draw_plot(plot_screen, plot3_rect, smooth_losses, "Training Loss", colors['orange'], "Loss")
        
        # Draw statistics
        stats_y = 580 if not losses else 320
        stats = [
            f"Total Episodes: {len(scores)}",
            f"Average Score: {np.mean(scores):.2f} ± {np.std(scores):.2f}",
            f"Best Score: {np.max(scores):.2f}",
            f"Success Rate: {sum(1 for s in scores if s > 5) / len(scores) * 100:.1f}%"
        ]
        
        if losses:
            stats.extend([
                f"Final Loss: {losses[-1]:.4f}",
                f"Average Loss: {np.mean(losses):.4f}"
            ])
        
        for i, stat in enumerate(stats):
            text = font.render(stat, True, colors['black'])
            plot_screen.blit(text, (600, stats_y + i * 25))
        
        # Draw instructions
        instructions = [
            "Press ESC or Q to close",
            "Training Results Visualization"
        ]
        for i, instruction in enumerate(instructions):
            text = font.render(instruction, True, colors['gray'])
            plot_screen.blit(text, (10, plot_height - 40 + i * 20))
        
        pygame.display.flip()
        clock.tick(60)
    
    pygame.quit()
    print("📊 Training visualization closed")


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
    print("🎓 Welcome to Simple DDQN Learning!")
    print("This implementation demonstrates key Deep RL concepts:")
    print("• Deep Q-Networks for value function approximation")
    print("• Double DQN to reduce overestimation bias")
    print("• Experience Replay for stable learning")
    print("• Target Networks for stable training")
    print("• Epsilon-Greedy exploration strategy")
    print("• 🎬 NEW: Parallel live demonstrations during training!")
    print("\n" + "="*60)
    
    try:
        # Train the agent with reasonable limits
        print("⏳ Training will stop automatically when:")
        print("  • Maximum episodes reached (600)")
        print("  • Agent consistently solves the environment (80% success)")
        print("  • Expected time: 2-5 minutes")
        print("  • 🎬 CONTINUOUS DEMO: Live demonstrations running non-stop during training!")
        print("\n🚀 Starting training with continuous live demonstrations...")
        
        agent, scores, losses = train_ddqn_agent(
            episodes=600,               # Reduced for faster learning
            render_frequency=10,        # Show progress every 10 episodes
            enable_parallel_demo=True   # Enable continuous parallel demonstrations
        )
        
        # Brief final demonstration after training (parallel demo stopped)
        print("\n🧪 Final demonstration of trained agent...")
        env = SimpleGridWorld()
        successful_episodes = sum(1 for score in scores if score > 5)
        
        # Run one final demonstration episode
        print(f"\n🎮 Final Demo")
        demonstrate_agent(env, agent, len(scores), successful_episodes, losses)
        
        env.close()
        
        # Always show pygame training results visualization
        print("\n📊 Showing training results in pygame...")
        create_pygame_plots(scores, losses)
        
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
        print("• Increase episodes for longer training")
        print("• Different learning rates in SimpleDDQNAgent")
        print("• Different network architectures in SimpleDQNNetwork")
        print("• Different exploration strategies (epsilon parameters)")
        print("• Different tau values for soft updates (0.001 to 0.01)")
        print("• Different training frequencies (1 to 10 steps)")
        print("• Different reward structures in SimpleGridWorld")
        print("• Disable parallel demo by setting enable_parallel_demo=False")
        
    except KeyboardInterrupt:
        print("\n\n⏹️  Training interrupted by user")
        print("The pygame visualization will still be shown with available data...")
        if 'scores' in locals() and scores:
            create_pygame_plots(scores, losses if 'losses' in locals() else [])
        else:
            print("⚠️  No training data available for visualization")
        
    except Exception as e:
        print(f"\n❌ An error occurred: {e}")
        print("This might be due to missing dependencies or other issues.")
        print("The pygame visualization will be shown if any data is available...")
        if 'scores' in locals() and scores:
            create_pygame_plots(scores, losses if 'losses' in locals() else [])
        import traceback
        traceback.print_exc()


if __name__ == "__main__":
    main()
