"""
Environment implementations for DDQN training.
Provides wrapper classes for various RL environments.
"""

from .gym_environment import GymEnvironment
from .custom_environment import CustomEnvironment
from .simple_grid_world import SimpleGridWorldEnvironment

def create_environment(env_name: str, **kwargs):
    """
    Factory function to create environments.
    
    Args:
        env_name: Name of the environment
        **kwargs: Additional arguments for environment creation
        
    Returns:
        Environment instance
    """
    # Check for simple grid world first
    if env_name.lower() == 'simple':
        return SimpleGridWorldEnvironment(env_name, **kwargs)
    
    # Try custom environments
    if env_name.lower() in ['custom', 'test']:
        return CustomEnvironment(env_name, **kwargs)
    
    # Try to create as Gym environment
    try:
        return GymEnvironment(env_name, **kwargs)
    except Exception as e:
        raise ValueError(f"Unknown environment: {env_name}. Error: {e}")

__all__ = ['create_environment', 'GymEnvironment', 'CustomEnvironment', 'SimpleGridWorldEnvironment']
