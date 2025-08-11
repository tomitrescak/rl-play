"""
DDQN (Double Deep Q-Network) Reinforcement Learning Package

This package provides a complete implementation of the Double Deep Q-Network algorithm
with various optimizations and utilities for training and visualization.

Classes:
    Environment: Abstract base class for RL environments
    Network: Neural network implementation with multiple architectures
    ReplayBuffer: Experience replay buffer with prioritized sampling
    DDQNAlgorithm: Main DDQN algorithm implementation
    TrainingRoutine: Training loop and management
    Visualization: Comprehensive plotting and analysis tools
"""

from .environment import Environment
from .network import Network
from .replay import ReplayBuffer, Experience
from .algorithm import DDQNAlgorithm
# from .training import TrainingRoutine
# from .visualization import Visualization

__version__ = "1.0.0"
__author__ = "DDQN Implementation"

__all__ = [
    "Environment",
    "Network", 
    "ReplayBuffer",
    "Experience",
    "DDQNAlgorithm",
    "TrainingRoutine",
    "Visualization"
]
