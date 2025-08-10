"""
Simple Grid World Environment for DDQN implementation.
Integrates the educational grid world from simple_ddqn_learning.py into the main framework.
"""
import numpy as np
import pygame
import sys
from typing import Tuple, Dict, Any, Optional
from ddqn.environment import Environment


class SimpleGridWorldEnvironment(Environment):
    """
    Simple Grid World environment for DDQN training.
    
    The agent (A) starts at position (0,0) and must reach the goal (G) at (4,4).
    There are obstacles (X) that end the episode with negative reward.
    
    Grid Layout (5x5):
    A . . X .
    . X . . .
    . . . X .
    X . . . .
    . . . . G
    
    Actions: 0=Up, 1=Right, 2=Down, 3=Left
    
    Reward Structure:
    - +10.0 for reaching the goal
    - -5.0 for hitting an obstacle  
    - -1.0 for hitting boundary
    - -0.01 for each step (to encourage efficiency)
    - +0.0 to +0.4 based on proximity to goal (closer = higher reward)
    """
    
    def __init__(self, env_name: str = "SimpleGridWorld", size: int = 5, num_obstacles: int = 4, **kwargs):
        """Initialize the simple grid world environment."""
        super().__init__(env_name)
        
        self.size = size
        self.start_pos = (0, 0)
        self.goal_pos = (size-1, size-1)
        self.num_obstacles = num_obstacles
        
        # Generate random obstacle positions
        self.obstacles = self._generate_random_obstacles()
        
        # Current state
        self.current_pos = self.start_pos
        self._done = False
        
        # Pygame setup for visualization
        pygame.init()
        self.cell_size = 80
        self.window_size = self.size * self.cell_size
        self.screen = None  # Only create when needed
        self.clock = None
        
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
        
        print("🌍 Simple Grid World Environment Created!")
        print(f"📍 Start: {self.start_pos}, Goal: {self.goal_pos}")
        print(f"🚧 Obstacles: {self.obstacles}")
    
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

    def reset(self) -> np.ndarray:
        """Reset environment to starting state and randomize obstacles."""
        self.current_pos = self.start_pos
        self._done = False
        self._info = {}
        # Generate new random obstacles for this episode
        self.obstacles = self._generate_random_obstacles()
        return self._get_state()
    
    def step(self, action: int) -> Tuple[np.ndarray, float, bool, Dict[str, Any]]:
        """
        Take an action in the environment.
        
        Args:
            action: 0=Up, 1=Right, 2=Down, 3=Left
            
        Returns:
            Tuple of (next_state, reward, done, info)
        """
        if self._done:
            return self._get_state(), 0, True, self._info
        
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
        
        # Check boundaries
        if new_y < 0 or new_y >= self.size or new_x < 0 or new_x >= self.size:
            reward = -1.0  # Penalty for hitting boundary
            # Stay in current position, so distance reward is 0
            distance_reward = 0
        else:
            self.current_pos = new_pos
            new_distance = manhattan_distance(new_pos, self.goal_pos)
            
            # Distance-based reward: higher reward for being closer to goal
            # Maximum distance in 5x5 grid is 8 (from (0,0) to (4,4))
            max_distance = (self.size - 1) + (self.size - 1)  # 8 for 5x5 grid
            
            # Inverse distance reward: closer = higher reward
            # Scale from 0 to 1, where 1 is at goal, 0 is furthest away
            # distance_reward = (max_distance - new_distance) / max_distance * 0.4
            
            # Calculate main reward based on new position
            if new_pos == self.goal_pos:
                reward = 10.0  # Big reward for reaching goal!
                self._done = True
                self._info = {'result': 'SUCCESS', 'goal_reached': True}
            elif new_pos in self.obstacles:
                reward = -5.0  # Penalty for hitting obstacle
                self._done = True
                self._info = {'result': 'FAILED', 'hit_obstacle': True}
            else:
                reward = -0.01  # Small penalty to encourage efficiency
            
            # Add distance reward to main reward
            # reward += distance_reward
        
        return self._get_state(), reward, self._done, self._info
    
    def render(self, mode: str = 'human') -> Optional[np.ndarray]:
        """
        Render the environment.
        
        Args:
            mode: Rendering mode ('human', 'rgb_array', etc.)
            
        Returns:
            Rendered frame if mode is 'rgb_array', None otherwise
        """
        if mode == 'human':
            self._render_pygame()
            return None
        elif mode == 'rgb_array':
            return self._render_rgb_array()
        else:
            return None
    
    def _render_pygame(self, episode_info=None):
        """Display the current state of the grid world using pygame."""
        # Initialize pygame display if not already done
        if self.screen is None:
            self.screen = pygame.display.set_mode((self.window_size, self.window_size))
            pygame.display.set_caption("DDQN Simple Grid World")
            self.clock = pygame.time.Clock()
        
        # Handle pygame events to prevent window from freezing
        for event in pygame.event.get():
            if event.type == pygame.QUIT:
                pygame.quit()
                self.screen = None
                return
        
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
        
        pygame.display.flip()
        if self.clock:
            self.clock.tick(60)  # 60 FPS
    
    def _render_rgb_array(self) -> np.ndarray:
        """Return the environment as an RGB array."""
        if self.screen is None:
            self.screen = pygame.display.set_mode((self.window_size, self.window_size))
        
        self._render_pygame()
        
        # Convert pygame surface to numpy array
        surf_array = pygame.surfarray.array3d(self.screen)
        # Pygame uses (width, height, channels), we need (height, width, channels)
        return np.transpose(surf_array, (1, 0, 2))
    
    def _get_state(self) -> np.ndarray:
        """Convert current position to state representation."""
        # Simple state: one-hot encoded position
        state = np.zeros(self.size * self.size, dtype=np.float32)
        index = self.current_pos[0] * self.size + self.current_pos[1]
        state[index] = 1.0
        self._state = state
        return state
    
    @property
    def observation_space_shape(self) -> Tuple[int, ...]:
        """Get the shape of the observation space."""
        return (self.size * self.size,)
    
    @property
    def action_space_size(self) -> int:
        """Get the size of the action space."""
        return 4  # Up, Right, Down, Left
    
    def close(self):
        """Close the environment and clean up resources."""
        if self.screen is not None:
            pygame.quit()
            self.screen = None
    
    def seed(self, seed: int):
        """Set random seed for reproducibility."""
        np.random.seed(seed)
    
    def render_with_info(self, episode_info=None):
        """Render with episode information - used for preview during training."""
        # Initialize pygame display if not already done
        if self.screen is None:
            total_width = self.window_size + 300  # Extra space for info panel
            self.screen = pygame.display.set_mode((total_width, self.window_size))
            pygame.display.set_caption("DDQN Simple Grid World - Training Preview")
            self.clock = pygame.time.Clock()
        
        # Handle pygame events to prevent window from freezing
        for event in pygame.event.get():
            if event.type == pygame.QUIT:
                pygame.quit()
                self.screen = None
                return
        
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
            
            # Fill info background
            info_rect = pygame.Rect(info_x, 0, 290, self.window_size)
            pygame.draw.rect(self.screen, self.colors['white'], info_rect)
            pygame.draw.rect(self.screen, self.colors['black'], info_rect, 2)
            
            # Draw title
            title = title_font.render("Training Info", True, self.colors['black'])
            self.screen.blit(title, (info_x + 10, 10))
            
            # Draw episode information
            y_offset = 50
            info_items = [
                f"Episode: {episode_info.get('episode', 'N/A')}",
                f"Step: {episode_info.get('step', 'N/A')}",
                f"Total Reward: {episode_info.get('total_reward', 0):.2f}",
                f"Epsilon: {episode_info.get('epsilon', 0):.3f}",
                f"Buffer Size: {episode_info.get('buffer_size', 0)}",
                f"Success Count: {episode_info.get('successful_episodes', 0)}",
                "",
                f"Avg Loss: {episode_info.get('avg_loss', 'N/A'):.4f}" if isinstance(episode_info.get('avg_loss', 0), (int, float)) else f"Loss: {episode_info.get('avg_loss', 'N/A')}",
                f"Learning Rate: {episode_info.get('learning_rate', 'N/A')}",
                "",
                f"Last Action: {['Up', 'Right', 'Down', 'Left'][episode_info.get('last_action', 0)] if isinstance(episode_info.get('last_action', 0), int) else 'None'}",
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
        
        pygame.display.flip()
        if self.clock:
            self.clock.tick(10)  # Slower for preview
