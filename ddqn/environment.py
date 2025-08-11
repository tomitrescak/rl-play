"""
Abstract Environment class for DDQN implementation.
Provides a common interface for all environments.
"""
from abc import ABC, abstractmethod
import numpy as np
from typing import Tuple, Any, Dict, Optional


class Environment(ABC):
    """Abstract base class for reinforcement learning environments."""
    
    def __init__(self, name: str):
        self.name = name
        self._state = None
        self._done = False
        self._info = {}
        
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
    def render_grid(self, screen, rect, colors, fonts):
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
