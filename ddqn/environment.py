"""
Abstract Environment class for DDQN implementation.
Provides a common interface for all environments.
"""
from abc import ABC, abstractmethod
import numpy as np
from typing import Tuple, Any, Dict, Optional


class Environment(ABC):
    """Abstract base class for reinforcement learning environments."""
    
    def __init__(self, name: str, is_demo: bool = False):
        self.name = name
        self._state = None
        self._done = False
        self._max_steps = 100000
        self._info = {}
        self.screen = None
        self.step_pause = 0

    @abstractmethod
    def reset(self) -> np.ndarray:
        """
        Reset the environment to initial state.
        
        Returns:
            Initial observation as numpy array
        """
        pass
    
    @abstractmethod
    def step(self, action: int) -> Tuple[np.ndarray, float, bool, Dict[str, Any]]:
        """
        Execute one time step within the environment.
        
        Args:
            action: Action to take in the environment
            
        Returns:
            Tuple of (observation, reward, done, info)
        """
        pass
    
    @abstractmethod
    def render(self, mode='human'):
        """
        Render the environment.
        
        Args:
            mode: Rendering mode ('human', 'rgb_array', etc.)
            
        Returns:
            Rendered frame if mode is 'rgb_array', None otherwise
        """
        pass
    
    @property
    @abstractmethod
    def observation_space_shape(self) -> Tuple[int, ...]:
        """Get the shape of the observation space."""
        pass
    
    @property
    @abstractmethod
    def action_space_size(self) -> int:
        """Get the size of the action space."""
        pass

    @property
    def actions_names(self):
        # Run episode
        return [f"Action {i}" for i in range(self.action_space_size)]
    
    @property
    @abstractmethod
    def network_type(self) -> str:
        """Get the type of neural network used by the agent."""
        pass
    
    @property
    @abstractmethod
    def hidden_layers(self) -> list[int]:
        """Get the hidden layers for the agent's neural network."""
        pass

    @property
    @abstractmethod
    def target_success_rate(self) -> float:
        """Get the target success rate for early stopping."""
        pass

    @abstractmethod
    def get_valid_actions(self) -> list[int]:
        """
        Get the list of valid actions for the current state.
        
        Returns:
            List of valid action indices
        """
        pass

    @property
    def max_steps(self) -> int:
        return self._max_steps  # Default max steps, can be overridden in subclasses

    @max_steps.setter
    def max_steps(self, value: int):
        """Set the maximum number of steps for the environment."""
        if value <= 0:
            raise ValueError("Max steps must be a positive integer.")
        self._max_steps = value

    @property
    def state(self) -> np.ndarray:
        """Get current state."""
        return self._state
    
    @property
    def done(self) -> bool:
        """Check if episode is done."""
        return self._done
    
    @done.setter
    def done(self, value: bool):
        """Set episode done status."""
        self._done = value
    
    @property
    def info(self) -> Dict[str, Any]:
        """Get additional info."""
        return self._info
    
    def close(self):
        """Close the environment and clean up resources."""
        pass
    
    def seed(self, seed: int):
        """Set random seed for reproducibility."""
        np.random.seed(seed)

    
