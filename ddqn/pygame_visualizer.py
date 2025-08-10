"""
Pygame-based animated visualization for DDQN training and testing.
Provides real-time visualization of the agent's behavior in custom environments.
"""
import pygame
import numpy as np
import sys
import time
from typing import Dict, Any, Optional, List, Tuple
from threading import Thread, Event
import queue

# Initialize pygame
pygame.init()


class PygameVisualizer:
    """
    Pygame-based visualizer for environments and agent behavior.
    """
    
    def __init__(self, 
                 width: int = 800, 
                 height: int = 600,
                 fps: int = 30,
                 title: str = "DDQN Agent Visualization"):
        """
        Initialize the pygame visualizer.
        
        Args:
            width: Window width
            height: Window height  
            fps: Frames per second
            title: Window title
        """
        self.width = width
        self.height = height
        self.fps = fps
        self.title = title
        
        # Initialize display
        self.screen = pygame.display.set_mode((width, height))
        pygame.display.set_caption(title)
        self.clock = pygame.time.Clock()
        
        # Colors
        self.colors = {
            'background': (50, 50, 50),
            'grid_line': (100, 100, 100),
            'agent': (0, 255, 0),
            'goal': (255, 215, 0),
            'obstacle': (255, 0, 0),
            'empty': (200, 200, 200),
            'text': (255, 255, 255),
            'path': (0, 150, 255),
            'visited': (150, 150, 255)
        }
        
        # Fonts
        self.font_large = pygame.font.Font(None, 36)
        self.font_medium = pygame.font.Font(None, 24)
        self.font_small = pygame.font.Font(None, 18)
        
        # Visualization state
        self.running = False
        self.environment_data = None
        self.agent_path = []
        self.visited_positions = set()
        self.current_episode = 0
        self.current_step = 0
        self.total_reward = 0.0
        self.epsilon = 1.0
        self.loss = 0.0
        
        # Animation
        self.agent_pos_smooth = (0, 0)
        self.animation_speed = 0.2
        
        print("Pygame visualizer initialized")
    
    def setup_gridworld(self, grid_size: int, obstacles: set, goal_pos: tuple, start_pos: tuple):
        """
        Setup visualization for GridWorld environment.
        
        Args:
            grid_size: Size of the grid
            obstacles: Set of obstacle positions
            goal_pos: Goal position
            start_pos: Start position
        """
        self.environment_data = {
            'type': 'gridworld',
            'grid_size': grid_size,
            'obstacles': obstacles,
            'goal_pos': goal_pos,
            'start_pos': start_pos
        }
        
        # Calculate grid drawing parameters
        grid_margin = 50
        available_width = self.width - 300 - 2 * grid_margin  # Leave space for info panel
        available_height = self.height - 2 * grid_margin
        
        self.cell_size = min(available_width // grid_size, available_height // grid_size)
        self.grid_offset_x = grid_margin
        self.grid_offset_y = (self.height - grid_size * self.cell_size) // 2
        
        print(f"GridWorld visualization setup: {grid_size}x{grid_size}, cell size: {self.cell_size}")
    
    def update_agent_state(self, position: tuple, episode: int, step: int, 
                          reward: float, total_reward: float, epsilon: float, 
                          loss: float = 0.0, done: bool = False):
        """
        Update the agent's current state for visualization.
        
        Args:
            position: Current agent position
            episode: Current episode number
            step: Current step number
            reward: Current step reward
            total_reward: Total episode reward
            epsilon: Current epsilon value
            loss: Current training loss
            done: Whether episode is done
        """
        # Smooth animation for position changes
        if hasattr(self, 'agent_pos_smooth'):
            old_pos = self.agent_pos_smooth
            new_pos = position
            # Linearly interpolate for smooth movement
            self.agent_pos_smooth = (
                old_pos[0] + (new_pos[0] - old_pos[0]) * self.animation_speed,
                old_pos[1] + (new_pos[1] - old_pos[1]) * self.animation_speed
            )
        else:
            self.agent_pos_smooth = position
        
        # Add to path and visited positions
        if position not in [pos for pos, _ in self.agent_path[-10:]]:  # Avoid duplicate recent positions
            self.agent_path.append((position, step))
            self.visited_positions.add(position)
        
        # Update state
        self.current_episode = episode
        self.current_step = step
        self.step_reward = reward
        self.total_reward = total_reward
        self.epsilon = epsilon
        self.loss = loss
        
        # Reset path on new episode
        if step == 0:
            self.agent_path = [(position, 0)]
            self.visited_positions = {position}
    
    def draw_gridworld(self):
        """Draw the GridWorld environment."""
        if not self.environment_data or self.environment_data['type'] != 'gridworld':
            return
        
        grid_size = self.environment_data['grid_size']
        obstacles = self.environment_data['obstacles']
        goal_pos = self.environment_data['goal_pos']
        start_pos = self.environment_data['start_pos']
        
        # Draw grid cells
        for y in range(grid_size):
            for x in range(grid_size):
                cell_x = self.grid_offset_x + x * self.cell_size
                cell_y = self.grid_offset_y + y * self.cell_size
                
                # Determine cell color
                if (y, x) in obstacles:
                    color = self.colors['obstacle']
                elif (y, x) == goal_pos:
                    color = self.colors['goal']
                elif (y, x) == start_pos:
                    color = self.colors['empty']
                elif (y, x) in self.visited_positions:
                    color = self.colors['visited']
                else:
                    color = self.colors['empty']
                
                # Draw cell
                pygame.draw.rect(self.screen, color, 
                               (cell_x, cell_y, self.cell_size, self.cell_size))
                
                # Draw grid lines
                pygame.draw.rect(self.screen, self.colors['grid_line'], 
                               (cell_x, cell_y, self.cell_size, self.cell_size), 1)
        
        # Draw agent path
        if len(self.agent_path) > 1:
            path_points = []
            for (y, x), step in self.agent_path[-20:]:  # Show last 20 steps
                center_x = self.grid_offset_x + x * self.cell_size + self.cell_size // 2
                center_y = self.grid_offset_y + y * self.cell_size + self.cell_size // 2
                path_points.append((center_x, center_y))
            
            if len(path_points) > 1:
                pygame.draw.lines(self.screen, self.colors['path'], False, path_points, 3)
        
        # Draw agent (with smooth animation)
        agent_y, agent_x = self.agent_pos_smooth
        agent_center_x = self.grid_offset_x + agent_x * self.cell_size + self.cell_size // 2
        agent_center_y = self.grid_offset_y + agent_y * self.cell_size + self.cell_size // 2
        agent_radius = self.cell_size // 3
        
        pygame.draw.circle(self.screen, self.colors['agent'], 
                         (int(agent_center_x), int(agent_center_y)), agent_radius)
        
        # Draw agent outline
        pygame.draw.circle(self.screen, (0, 0, 0), 
                         (int(agent_center_x), int(agent_center_y)), agent_radius, 2)
    
    def draw_info_panel(self):
        """Draw the information panel."""
        panel_x = self.width - 280
        panel_y = 20
        panel_width = 260
        
        # Background for info panel
        pygame.draw.rect(self.screen, (30, 30, 30), 
                        (panel_x - 10, panel_y - 10, panel_width, self.height - 40))
        pygame.draw.rect(self.screen, self.colors['grid_line'], 
                        (panel_x - 10, panel_y - 10, panel_width, self.height - 40), 2)
        
        # Title
        title_text = self.font_large.render("DDQN Agent", True, self.colors['text'])
        self.screen.blit(title_text, (panel_x, panel_y))
        y_offset = 50
        
        # Episode info
        info_texts = [
            f"Episode: {self.current_episode}",
            f"Step: {self.current_step}",
            f"Step Reward: {self.step_reward:.3f}",
            f"Total Reward: {self.total_reward:.2f}",
            f"Epsilon: {self.epsilon:.3f}",
            f"Loss: {self.loss:.4f}",
            "",
            "Environment Info:",
        ]
        
        if self.environment_data:
            info_texts.extend([
                f"Grid Size: {self.environment_data['grid_size']}x{self.environment_data['grid_size']}",
                f"Obstacles: {len(self.environment_data['obstacles'])}",
                f"Goal: {self.environment_data['goal_pos']}",
                f"Visited: {len(self.visited_positions)} cells"
            ])
        
        for i, text in enumerate(info_texts):
            if text == "":
                y_offset += 15
                continue
            
            font = self.font_medium if not text.startswith(" ") else self.font_small
            color = self.colors['text']
            
            if text.startswith("Environment Info:"):
                color = self.colors['goal']
                
            text_surface = font.render(text, True, color)
            self.screen.blit(text_surface, (panel_x, panel_y + y_offset))
            y_offset += 25
        
        # Legend
        legend_y = panel_y + y_offset + 30
        legend_items = [
            ("Agent", self.colors['agent']),
            ("Goal", self.colors['goal']),
            ("Obstacle", self.colors['obstacle']),
            ("Visited", self.colors['visited']),
            ("Path", self.colors['path'])
        ]
        
        legend_text = self.font_medium.render("Legend:", True, self.colors['text'])
        self.screen.blit(legend_text, (panel_x, legend_y))
        legend_y += 30
        
        for label, color in legend_items:
            # Draw color box
            pygame.draw.rect(self.screen, color, (panel_x, legend_y, 15, 15))
            pygame.draw.rect(self.screen, self.colors['grid_line'], (panel_x, legend_y, 15, 15), 1)
            
            # Draw label
            label_text = self.font_small.render(label, True, self.colors['text'])
            self.screen.blit(label_text, (panel_x + 20, legend_y))
            legend_y += 20
    
    def draw_performance_graph(self):
        """Draw a simple performance graph."""
        if len(self.agent_path) < 2:
            return
        
        graph_x = 20
        graph_y = self.height - 120
        graph_width = 200
        graph_height = 80
        
        # Background
        pygame.draw.rect(self.screen, (20, 20, 20), (graph_x, graph_y, graph_width, graph_height))
        pygame.draw.rect(self.screen, self.colors['grid_line'], (graph_x, graph_y, graph_width, graph_height), 1)
        
        # Title
        title = self.font_small.render("Steps per Episode", True, self.colors['text'])
        self.screen.blit(title, (graph_x + 5, graph_y - 20))
        
        # Simple visualization of recent performance
        max_steps = max(step for _, step in self.agent_path[-10:]) if self.agent_path else 1
        
        for i, (_, step) in enumerate(self.agent_path[-10:]):
            bar_height = int((step / max_steps) * (graph_height - 10))
            bar_x = graph_x + 5 + i * 18
            bar_y = graph_y + graph_height - bar_height - 5
            
            color = self.colors['goal'] if step < max_steps * 0.5 else self.colors['obstacle']
            pygame.draw.rect(self.screen, color, (bar_x, bar_y, 15, bar_height))
    
    def handle_events(self) -> bool:
        """Handle pygame events. Returns False if should quit."""
        for event in pygame.event.get():
            if event.type == pygame.QUIT:
                return False
            elif event.type == pygame.KEYDOWN:
                if event.key == pygame.K_ESCAPE:
                    return False
                elif event.key == pygame.K_SPACE:
                    # Pause/unpause (could be implemented)
                    pass
                elif event.key == pygame.K_r:
                    # Reset visualization
                    self.agent_path = []
                    self.visited_positions = set()
        
        return True
    
    def render_frame(self):
        """Render a single frame."""
        # Clear screen
        self.screen.fill(self.colors['background'])
        
        # Draw environment
        self.draw_gridworld()
        
        # Draw UI elements
        self.draw_info_panel()
        self.draw_performance_graph()
        
        # Update display
        pygame.display.flip()
        self.clock.tick(self.fps)
    
    def start(self):
        """Start the visualization loop."""
        self.running = True
        print("Starting pygame visualization...")
        
        while self.running:
            if not self.handle_events():
                break
            
            self.render_frame()
        
        self.close()
    
    def close(self):
        """Close the visualizer."""
        self.running = False
        pygame.quit()
        print("Pygame visualizer closed")


class EnvironmentVisualizer:
    """
    High-level interface for visualizing environment interactions.
    """
    
    def __init__(self, environment, agent=None, **pygame_kwargs):
        """
        Initialize environment visualizer.
        
        Args:
            environment: The environment to visualize
            agent: Optional agent for visualization
            **pygame_kwargs: Arguments for pygame visualizer
        """
        self.environment = environment
        self.agent = agent
        self.visualizer = PygameVisualizer(**pygame_kwargs)
        
        # Setup based on environment type
        self._setup_environment()
        
        # Threading for non-blocking visualization
        self.visualization_thread = None
        self.should_stop = Event()
    
    def _setup_environment(self):
        """Setup visualizer based on environment type."""
        env_name = self.environment.name.lower()
        
        if 'grid' in env_name or hasattr(self.environment, 'grid_size'):
            # GridWorld environment
            self.visualizer.setup_gridworld(
                grid_size=self.environment.grid_size,
                obstacles=self.environment.obstacles,
                goal_pos=self.environment.goal_pos,
                start_pos=self.environment.start_pos
            )
    
    def update(self, state, action, reward, next_state, done, info):
        """
        Update visualization with new environment step.
        
        Args:
            state: Current state
            action: Action taken
            reward: Reward received
            next_state: Next state
            done: Whether episode is done
            info: Additional info from environment
        """
        if hasattr(self.environment, 'current_pos'):
            position = self.environment.current_pos
            episode = getattr(self, '_current_episode', 0)
            step = getattr(self, '_current_step', 0)
            total_reward = getattr(self, '_total_reward', 0.0)
            epsilon = getattr(self.agent, 'epsilon', 1.0) if self.agent else 1.0
            loss = getattr(self, '_current_loss', 0.0)
            
            self.visualizer.update_agent_state(
                position=position,
                episode=episode,
                step=step,
                reward=reward,
                total_reward=total_reward,
                epsilon=epsilon,
                loss=loss,
                done=done
            )
    
    def set_episode_info(self, episode: int, step: int, total_reward: float, 
                        epsilon: float = 1.0, loss: float = 0.0):
        """Set current episode information."""
        self._current_episode = episode
        self._current_step = step
        self._total_reward = total_reward
        self._current_loss = loss
    
    def start_async(self):
        """Start visualization in a separate thread."""
        if self.visualization_thread is None or not self.visualization_thread.is_alive():
            self.should_stop.clear()
            self.visualization_thread = Thread(target=self._run_visualization)
            self.visualization_thread.daemon = True
            self.visualization_thread.start()
    
    def _run_visualization(self):
        """Run visualization loop."""
        self.visualizer.start()
    
    def stop(self):
        """Stop the visualization."""
        self.should_stop.set()
        self.visualizer.running = False
        if self.visualization_thread and self.visualization_thread.is_alive():
            self.visualization_thread.join(timeout=1.0)
    
    def render_frame(self):
        """Render a single frame (for synchronous use)."""
        self.visualizer.render_frame()
    
    def is_running(self):
        """Check if visualization is running."""
        return self.visualizer.running
