"""
Gym Environment wrapper for DDQN implementation.
Provides compatibility with OpenAI Gym and Gymnasium environments.
"""
import numpy as np
import gymnasium as gym
from typing import Tuple, Dict, Any, Optional
from ddqn.environment import Environment
import pygame

params = {
    # Network configuration
    "network_type": "dense",  # Network type for the agent
    "hidden_layers": [128, 64],  # Hidden layers for the agent's neural network

    # General Configuration
    "target_success_rate": 0.99,  # Target success rate for early stopping
}

class GymEnvironment(Environment):
    """
    Wrapper for OpenAI Gym/Gymnasium environments.
    Provides a unified interface for DDQN training.
    """

    def __init__(self, env_name: str, render_mode: Optional[str] = "human", is_demo: bool = False, **kwargs):
        """
        Initialize Gym environment wrapper.
        
        Args:
            env_name: Name of the Gym environment
            render_mode: Rendering mode ('human', 'rgb_array', etc.)
            **kwargs: Additional arguments for environment creation
        """
        super().__init__(env_name)
        
        self.env_name = env_name
        self.render_mode = render_mode
        
        # Create the environment
        try:
            # Try gymnasium first
            if render_mode:
                self.env = gym.make(env_name, render_mode=render_mode, **kwargs)
            else:
                self.env = gym.make(env_name, **kwargs)
        except Exception as e:
            # Fallback to gym if gymnasium fails
            try:
                import gym as old_gym
                self.env = old_gym.make(env_name, **kwargs)
            except Exception as e2:
                raise ValueError(f"Could not create environment {env_name}. "
                               f"Gymnasium error: {e}, Gym error: {e2}")
        
        # Store environment info
        self._observation_space_shape = self._get_observation_shape()
        self._action_space_size = self._get_action_size()
        self.valid_actions = list(range(self._action_space_size))
        
        print(f"Created environment: {env_name}")
        print(f"Observation space: {self._observation_space_shape}")
        print(f"Action space: {self._action_space_size}")

    @property
    def hidden_layers(self):
        """Get the hidden layers configuration for the agent."""
        return params.get("hidden_layers", [128, 64])
    
    @property
    def actions_names(self):
        # Get action names based on environment name
        env_name_lower = self.env_name.lower()
        
        if "cartpole" in env_name_lower:
            return ["Left", "Right"]
        elif "mountaincar" in env_name_lower:
            return ["Accelerate Left", "No Action", "Accelerate Right"]
        elif "acrobot" in env_name_lower:
            return ["Negative Torque", "No Torque", "Positive Torque"]
        elif "lunarlander" in env_name_lower:
            return ["Do Nothing", "Fire Left Engine", "Fire Main Engine", "Fire Right Engine"]
        elif "taxi" in env_name_lower:
            return ["South", "North", "East", "West", "Pickup", "Dropoff"]
        elif "frozenlake" in env_name_lower:
            return ["Left", "Down", "Right", "Up"]
        elif "cliffwalking" in env_name_lower:
            return ["Up", "Right", "Down", "Left"]
        elif "blackjack" in env_name_lower:
            return ["Stick", "Hit"]
        elif "pendulum" in env_name_lower:
            return [f"Torque {i}" for i in range(self.action_space_size)]
        elif "bipedalwalker" in env_name_lower:
            return [f"Joint {i}" for i in range(self.action_space_size)]
        elif "carracing" in env_name_lower:
            return ["Steer", "Gas", "Brake"]
        else:
            return [f"Action {i}" for i in range(self.action_space_size)]
    
    @property
    def network_type(self):
        """Get the type of neural network used by the agent."""
        return params.get("network_type", "dense")
    
    @property
    def target_success_rate(self):
        """Get the target success rate for early stopping."""
        return params.get("target_success_rate", 0.99)
    
    def _get_observation_shape(self) -> Tuple[int, ...]:
        """Get observation space shape."""
        obs_space = self.env.observation_space
        
        if hasattr(obs_space, 'shape'):
            return obs_space.shape[0]
        elif hasattr(obs_space, 'n'):
            # Discrete observation space
            return (obs_space.n,)
        else:
            raise ValueError(f"Unsupported observation space: {type(obs_space)}")
        
    def get_valid_actions(self):
        """Get all valid actions for this environment."""
        return self.valid_actions
    
    def _get_action_size(self) -> int:
        """Get action space size."""
        action_space = self.env.action_space
        
        if hasattr(action_space, 'n'):
            # Discrete action space
            return action_space.n
        elif hasattr(action_space, 'shape'):
            # Continuous action space - not supported yet
            raise ValueError("Continuous action spaces not supported yet")
        else:
            raise ValueError(f"Unsupported action space: {type(action_space)}")
    
    def reset(self) -> np.ndarray:
        """Reset the environment."""
        try:
            # Gymnasium style (returns observation and info)
            obs, self._info = self.env.reset()
        except ValueError:
            # Old gym style (returns only observation)
            obs = self.env.reset()
            self._info = {}
        
        # Ensure observation is numpy array
        if not isinstance(obs, np.ndarray):
            obs = np.array(obs)
        
        self._state = obs
        self._done = False
        return obs
    
    def step(self, action: int) -> Tuple[np.ndarray, float, bool, Dict[str, Any]]:
        """Take a step in the environment."""
        try:
            # Gymnasium style (returns 5 values)
            obs, reward, terminated, truncated, info = self.env.step(action)
            done = terminated or truncated
        except ValueError:
            # Old gym style (returns 4 values)
            obs, reward, done, info = self.env.step(action)
        
        # Ensure observation is numpy array
        if not isinstance(obs, np.ndarray):
            obs = np.array(obs)
        
        self._state = obs
        self._done = done
        self._info = info
        
        return obs, float(reward), done, info
    
    def render(self, mode: str = 'human') -> Optional[np.ndarray]:
        """Render the environment."""
        try:
            if hasattr(self.env, 'render'):
                if mode == 'rgb_array':
                    return self.env.render()
                else:
                    self.env.render()
                    return None
            else:
                return None
        except Exception as e:
            print(f"Rendering failed: {e}")
            return None
    
    def render_grid(self, screen, rect, colors, fonts):
        pass
        
        

    @property
    def observation_space_shape(self) -> Tuple[int, ...]:
        """Get the shape of the observation space."""
        return self._observation_space_shape
    
    @property
    def action_space_size(self) -> int:
        """Get the size of the action space."""
        return self._action_space_size
    
    def close(self):
        """Close the environment."""
        if hasattr(self.env, 'close'):
            self.env.close()
    
    def seed(self, seed: int):
        """Set random seed."""
        super().seed(seed)
        
        # Set environment seed
        try:
            if hasattr(self.env, 'seed'):
                self.env.seed(seed)
            elif hasattr(self.env, 'reset') and 'seed' in self.env.reset.__code__.co_varnames:
                # For newer gymnasium environments
                pass  # Seed will be passed in reset()
        except Exception as e:
            print(f"Warning: Could not set environment seed: {e}")
    
    def get_env_info(self) -> Dict[str, Any]:
        """Get environment information."""
        info = {
            'name': self.env_name,
            'observation_space_shape': self.observation_space_shape,
            'action_space_size': self.action_space_size,
        }
        
        # Add environment-specific info if available
        if hasattr(self.env, 'spec') and self.env.spec:
            info['spec_id'] = self.env.spec.id
            info['max_episode_steps'] = getattr(self.env.spec, 'max_episode_steps', None)
            info['reward_threshold'] = getattr(self.env.spec, 'reward_threshold', None)
        
        return info
