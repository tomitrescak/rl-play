"""
Custom Environment example for DDQN implementation.
Demonstrates how to create custom environments that inherit from the base Environment class.
"""
import numpy as np
from typing import Tuple, Dict, Any, Optional
from ddqn.environment import Environment


class CustomEnvironment(Environment):
    """
    Example custom environment - Simple Grid World.
    
    The agent starts at (0,0) and needs to reach the goal at (grid_size-1, grid_size-1).
    There are obstacles that give negative reward and end the episode.
    """
    
    def __init__(self, env_name: str = "GridWorld", grid_size: int = 5, **kwargs):
        """
        Initialize custom grid world environment.
        
        Args:
            env_name: Name of the environment
            grid_size: Size of the grid (grid_size x grid_size)
            **kwargs: Additional arguments
        """
        super().__init__(env_name)
        
        self.grid_size = grid_size
        self.start_pos = (0, 0)
        self.goal_pos = (grid_size - 1, grid_size - 1)
        
        # Create obstacles (random positions, avoiding start and goal)
        np.random.seed(42)  # For reproducible obstacles
        self.obstacles = set()
        num_obstacles = max(1, grid_size // 2)
        
        while len(self.obstacles) < num_obstacles:
            pos = (np.random.randint(0, grid_size), np.random.randint(0, grid_size))
            if pos != self.start_pos and pos != self.goal_pos:
                self.obstacles.add(pos)
        
        # Current position
        self.current_pos = self.start_pos
        
        # Action mapping: 0=up, 1=right, 2=down, 3=left
        self.action_map = {
            0: (-1, 0),  # up
            1: (0, 1),   # right
            2: (1, 0),   # down
            3: (0, -1)   # left
        }
        
        # Episode tracking
        self.max_steps = grid_size * grid_size * 2  # Prevent infinite episodes
        self.current_step = 0
        
        print(f"Created {env_name} environment:")
        print(f"Grid size: {grid_size}x{grid_size}")
        print(f"Start: {self.start_pos}, Goal: {self.goal_pos}")
        print(f"Obstacles: {self.obstacles}")
    
    def reset(self) -> np.ndarray:
        """Reset environment to initial state."""
        self.current_pos = self.start_pos
        self.current_step = 0
        self._done = False
        self._info = {}
        
        # State is current position as one-hot encoded vector
        self._state = self._position_to_state(self.current_pos)
        return self._state
    
    def step(self, action: int) -> Tuple[np.ndarray, float, bool, Dict[str, Any]]:
        """Take a step in the environment."""
        if self._done:
            return self._state, 0.0, True, self._info
        
        # Get action direction
        if action not in self.action_map:
            raise ValueError(f"Invalid action: {action}")
        
        dy, dx = self.action_map[action]
        new_y = self.current_pos[0] + dy
        new_x = self.current_pos[1] + dx
        new_pos = (new_y, new_x)
        
        # Check bounds
        if not (0 <= new_y < self.grid_size and 0 <= new_x < self.grid_size):
            # Hit boundary - stay in place, small negative reward
            reward = -0.1
            new_pos = self.current_pos
        else:
            self.current_pos = new_pos
            
            # Calculate reward
            if new_pos == self.goal_pos:
                # Reached goal
                reward = 10.0
                self._done = True
            elif new_pos in self.obstacles:
                # Hit obstacle
                reward = -5.0
                self._done = True
            else:
                # Normal step - small negative reward to encourage efficiency
                reward = -0.01
        
        self.current_step += 1
        
        # Check if max steps reached
        if self.current_step >= self.max_steps:
            self._done = True
            reward += -1.0  # Penalty for taking too long
        
        # Update state
        self._state = self._position_to_state(self.current_pos)
        
        # Info
        self._info = {
            'position': self.current_pos,
            'step': self.current_step,
            'goal_reached': self.current_pos == self.goal_pos,
            'hit_obstacle': self.current_pos in self.obstacles
        }
        
        return self._state, reward, self._done, self._info
    
    def render(self, mode: str = 'human') -> Optional[np.ndarray]:
        """Render the environment."""
        if mode == 'human':
            print("\n" + "="*30)
            print(f"Step: {self.current_step}, Position: {self.current_pos}")
            
            # Create grid representation
            grid = [['.' for _ in range(self.grid_size)] for _ in range(self.grid_size)]
            
            # Mark obstacles
            for obs in self.obstacles:
                grid[obs[0]][obs[1]] = 'X'
            
            # Mark goal
            grid[self.goal_pos[0]][self.goal_pos[1]] = 'G'
            
            # Mark current position
            grid[self.current_pos[0]][self.current_pos[1]] = 'A'
            
            # Print grid
            for row in grid:
                print(' '.join(row))
            
            print("Legend: A=Agent, G=Goal, X=Obstacle, .=Empty")
            print("="*30)
            
        elif mode == 'rgb_array':
            # Return a simple RGB array representation
            rgb_array = np.zeros((self.grid_size, self.grid_size, 3), dtype=np.uint8)
            
            # Set colors
            for i in range(self.grid_size):
                for j in range(self.grid_size):
                    if (i, j) == self.current_pos:
                        rgb_array[i, j] = [0, 255, 0]  # Green for agent
                    elif (i, j) == self.goal_pos:
                        rgb_array[i, j] = [255, 255, 0]  # Yellow for goal
                    elif (i, j) in self.obstacles:
                        rgb_array[i, j] = [255, 0, 0]  # Red for obstacles
                    else:
                        rgb_array[i, j] = [255, 255, 255]  # White for empty
            
            return rgb_array
        
        return None
    
    def _position_to_state(self, position: Tuple[int, int]) -> np.ndarray:
        """Convert position to state representation."""
        # Simple one-hot encoding of position
        state = np.zeros(self.grid_size * self.grid_size, dtype=np.float32)
        idx = position[0] * self.grid_size + position[1]
        state[idx] = 1.0
        return state
    
    @property
    def observation_space_shape(self) -> Tuple[int, ...]:
        """Get the shape of the observation space."""
        return (self.grid_size * self.grid_size,)
    
    @property
    def action_space_size(self) -> int:
        """Get the size of the action space."""
        return 4  # up, right, down, left
    
    def get_env_info(self) -> Dict[str, Any]:
        """Get environment information."""
        return {
            'name': self.name,
            'grid_size': self.grid_size,
            'start_pos': self.start_pos,
            'goal_pos': self.goal_pos,
            'obstacles': list(self.obstacles),
            'max_steps': self.max_steps,
            'observation_space_shape': self.observation_space_shape,
            'action_space_size': self.action_space_size
        }


class SimpleTestEnvironment(Environment):
    """
    Very simple test environment for debugging.
    Agent has 2 actions, gets reward of 1 for action 1, -1 for action 0.
    Episode ends after 10 steps.
    """
    
    def __init__(self, env_name: str = "SimpleTest", **kwargs):
        super().__init__(env_name)
        self.max_steps = 10
        self.current_step = 0
    
    def reset(self) -> np.ndarray:
        self.current_step = 0
        self._done = False
        self._state = np.array([self.current_step / self.max_steps], dtype=np.float32)
        return self._state
    
    def step(self, action: int) -> Tuple[np.ndarray, float, bool, Dict[str, Any]]:
        self.current_step += 1
        
        # Reward: +1 for action 1, -1 for action 0
        reward = 1.0 if action == 1 else -1.0
        
        # Done after max_steps
        self._done = self.current_step >= self.max_steps
        
        # State is just the normalized step number
        self._state = np.array([self.current_step / self.max_steps], dtype=np.float32)
        
        self._info = {'step': self.current_step}
        
        return self._state, reward, self._done, self._info
    
    def render(self, mode: str = 'human') -> Optional[np.ndarray]:
        if mode == 'human':
            print(f"SimpleTest - Step: {self.current_step}/{self.max_steps}")
        return None
    
    @property
    def observation_space_shape(self) -> Tuple[int, ...]:
        return (1,)
    
    @property
    def action_space_size(self) -> int:
        return 2
