"""
Experience Replay Buffer for DDQN implementation.
Stores and samples experiences for training the neural network.
"""
import numpy as np
import random
from collections import deque, namedtuple
from typing import List, Tuple, Optional


# Define experience tuple
Experience = namedtuple('Experience', [
    'state', 'action', 'reward', 'next_state', 'done'
])


class ReplayBuffer:
    """Experience replay buffer with prioritized sampling support."""
    
    def __init__(
        self,
        capacity: int = 100000,
        prioritized: bool = False,
        alpha: float = 0.6,
        beta: float = 0.4,
        beta_increment: float = 0.001
    ):
        """
        Initialize the replay buffer.
        
        Args:
            capacity: Maximum number of experiences to store
            prioritized: Whether to use prioritized experience replay
            alpha: Prioritization exponent (0 = uniform, 1 = full prioritization)
            beta: Importance sampling exponent (for bias correction)
            beta_increment: Increment for beta per sampling step
        """
        self.capacity = capacity
        self.prioritized = prioritized
        self.alpha = alpha
        self.beta = beta
        self.beta_increment = beta_increment
        self.epsilon = 1e-6  # Small constant to avoid zero probabilities
        
        # Storage
        self.buffer = deque(maxlen=capacity)
        
        # Prioritized replay components
        if self.prioritized:
            self.priorities = deque(maxlen=capacity)
            self.max_priority = 1.0
    
    def add(
        self,
        state: np.ndarray,
        action: int,
        reward: float,
        next_state: np.ndarray,
        done: bool,
        priority: Optional[float] = None
    ):
        """
        Add an experience to the buffer.
        
        Args:
            state: Current state
            action: Action taken
            reward: Reward received
            next_state: Next state
            done: Whether episode ended
            priority: Priority for prioritized replay (optional)
        """
        experience = Experience(state, action, reward, next_state, done)
        self.buffer.append(experience)
        
        if self.prioritized:
            if priority is None:
                priority = self.max_priority
            self.priorities.append(priority)
    
    def sample(self, batch_size: int) -> Tuple[np.ndarray, ...]:
        """
        Sample a batch of experiences.
        
        Args:
            batch_size: Number of experiences to sample
            
        Returns:
            Tuple of (states, actions, rewards, next_states, dones, weights, indices)
            For non-prioritized replay, weights and indices are None
        """
        if len(self.buffer) < batch_size:
            raise ValueError(f"Not enough experiences in buffer: {len(self.buffer)} < {batch_size}")
        
        if self.prioritized:
            return self._prioritized_sample(batch_size)
        else:
            return self._uniform_sample(batch_size)
    
    def _uniform_sample(self, batch_size: int) -> Tuple[np.ndarray, ...]:
        """Sample uniformly from the buffer."""
        experiences = random.sample(self.buffer, batch_size)
        
        # Check if we have new dict format or legacy array format
        first_state = experiences[0].state
        if isinstance(first_state, dict):
            # New format: dict with 'grid' and 'vector'
            states = {
                'grid': np.array([e.state['grid'] for e in experiences]),
                'vector': np.array([e.state['vector'] for e in experiences])
            }
            next_states = {
                'grid': np.array([e.next_state['grid'] for e in experiences]),
                'vector': np.array([e.next_state['vector'] for e in experiences])
            }
        else:
            # Legacy format: numpy arrays
            states = np.array([e.state for e in experiences])
            next_states = np.array([e.next_state for e in experiences])
        
        actions = np.array([e.action for e in experiences])
        rewards = np.array([e.reward for e in experiences], dtype=np.float32)
        dones = np.array([e.done for e in experiences], dtype=bool)
        
        return states, actions, rewards, next_states, dones, None, None
    
    def _prioritized_sample(self, batch_size: int) -> Tuple[np.ndarray, ...]:
        """Sample based on priorities."""
        # Convert priorities to probabilities
        priorities = np.array(self.priorities, dtype=np.float32)
        probabilities = priorities ** self.alpha
        probabilities /= probabilities.sum()
        
        # Sample indices based on probabilities
        indices = np.random.choice(
            len(self.buffer), size=batch_size, p=probabilities
        )
        
        # Get experiences
        experiences = [self.buffer[i] for i in indices]
        
        # Calculate importance sampling weights
        weights = (len(self.buffer) * probabilities[indices]) ** (-self.beta)
        weights /= weights.max()  # Normalize for stability
        
        # Update beta
        self.beta = min(1.0, self.beta + self.beta_increment)
        
        # Check if we have new dict format or legacy array format
        first_state = experiences[0].state
        if isinstance(first_state, dict):
            # New format: dict with 'grid' and 'vector'
            states = {
                'grid': np.array([e.state['grid'] for e in experiences]),
                'vector': np.array([e.state['vector'] for e in experiences])
            }
            next_states = {
                'grid': np.array([e.next_state['grid'] for e in experiences]),
                'vector': np.array([e.next_state['vector'] for e in experiences])
            }
        else:
            # Legacy format: numpy arrays
            states = np.array([e.state for e in experiences])
            next_states = np.array([e.next_state for e in experiences])
        
        actions = np.array([e.action for e in experiences])
        rewards = np.array([e.reward for e in experiences], dtype=np.float32)
        dones = np.array([e.done for e in experiences], dtype=bool)
        
        return states, actions, rewards, next_states, dones, weights, indices
    
    def update_priorities(self, indices: np.ndarray, priorities: np.ndarray):
        """
        Update priorities for sampled experiences.
        
        Args:
            indices: Indices of experiences to update
            priorities: New priorities (typically TD errors)
        """
        if not self.prioritized:
            return
        
        for idx, priority in zip(indices, priorities):
            # Add epsilon to avoid zero probabilities
            priority = abs(priority) + self.epsilon
            self.priorities[idx] = priority
            self.max_priority = max(self.max_priority, priority)
    
    def __len__(self) -> int:
        """Return the current size of the buffer."""
        return len(self.buffer)
    
    def is_ready(self, batch_size: int) -> bool:
        """Check if buffer has enough experiences for sampling."""
        return len(self.buffer) >= batch_size
    
    def clear(self):
        """Clear the buffer."""
        self.buffer.clear()
        if self.prioritized:
            self.priorities.clear()
            self.max_priority = 1.0
    
    def get_statistics(self) -> dict:
        """Get buffer statistics."""
        stats = {
            'size': len(self.buffer),
            'capacity': self.capacity,
            'utilization': len(self.buffer) / self.capacity,
            'prioritized': self.prioritized
        }
        
        if self.prioritized and len(self.priorities) > 0:
            priorities_array = np.array(self.priorities)
            stats.update({
                'max_priority': self.max_priority,
                'mean_priority': np.mean(priorities_array),
                'std_priority': np.std(priorities_array),
                'beta': self.beta
            })
        
        return stats
