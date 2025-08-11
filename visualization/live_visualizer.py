"""
Live Training Visualizer for DDQN Learning.

A reusable pygame-based visualizer that shows:
1. Grid world environment rendering on the left
2. Episode information and training plots on the right

The visualizer can be used with any environment that provides the expected state format.
"""

import pygame
import numpy as np
import matplotlib.pyplot as plt
import matplotlib.backends.backend_agg as agg
from typing import Dict, Any, List, Optional, Callable
import threading
import time


class LiveTrainingVisualizer:
    """
    A reusable pygame-based visualizer for live training visualization.
    
    Features:
    - Grid environment rendering on the left
    - Episode information panel
    - Four training plots (scores, loss, epsilon, steps)
    - Thread-safe rendering
    - Customizable grid rendering function
    """
    
    def __init__(self, num_graphs: int = 4, grid_size: int = 5, 
                 grid_render_function: Optional[Callable] = None):
        """
        Initialize the live training visualizer.
        
        Args:
            num_graphs (int): Number of training graphs to display (default: 4)
            grid_size (int): Size of the grid environment (default: 5)
            grid_render_function (Callable): Custom function to render the grid environment
        """
        self.num_graphs = num_graphs
        self.grid_size = grid_size
        self.grid_render_function = grid_render_function
        
        # Calculate dimensions
        self.cell_size = 80
        self.grid_width = self.grid_size * self.cell_size
        self.info_panel_width = 200
        self.spacing = 20
        
        # Total window dimensions
        self.window_width = self.grid_width + self.spacing + self.info_panel_width + self.spacing
        self.window_height = max(800, self.grid_width + 100)
        
        # Initialize pygame
        pygame.init()
        self.screen = pygame.display.set_mode((self.window_width, self.window_height))
        pygame.display.set_caption("DDQN Training - Live Visualization")
        self.clock = pygame.time.Clock()
        
        # Colors
        self.colors = {
            'background': (30, 30, 40),
            'white': (255, 255, 255),
            'black': (0, 0, 0),
            'blue': (0, 100, 255),
            'green': (0, 255, 0),
            'red': (255, 0, 0),
            'orange': (255, 165, 0),
            'gray': (128, 128, 128),
            'light_blue': (173, 216, 230),
            'dark_gray': (80, 80, 80),
            'light_gray': (200, 200, 200)
        }
        
        # Fonts
        self.fonts = {
            'large': pygame.font.Font(None, 24),
            'medium': pygame.font.Font(None, 20),
            'small': pygame.font.Font(None, 16)
        }
        
        # Layout rectangles
        self._setup_layout()
        
        # Thread safety
        self._render_lock = threading.Lock()
        self._running = True
        
        print(f"🎨 LiveTrainingVisualizer initialized:")
        print(f"   Window size: {self.window_width}x{self.window_height}")
        print(f"   Grid size: {grid_size}x{grid_size} ({self.grid_width}x{self.grid_width}px)")
        print(f"   Info panel: {self.info_panel_width}px width")
        print(f"   Number of graphs: {num_graphs}")
    
    def _setup_layout(self):
        """Setup the layout rectangles for different components."""
        # Grid area (left side)
        self.grid_rect = pygame.Rect(
            self.spacing, 
            self.spacing, 
            self.grid_width, 
            self.grid_width
        )
        
        # Info panel area (right side, top)
        info_panel_x = self.grid_width + 2 * self.spacing
        self.info_panel_rect = pygame.Rect(
            info_panel_x,
            self.spacing,
            self.info_panel_width,
            200
        )
        
        # Graph areas (right side, below info panel)
        graph_width = self.info_panel_width
        graph_height = min(120, (self.window_height - 250 - self.spacing * 2) // self.num_graphs)
        
        self.graph_rects = []
        for i in range(self.num_graphs):
            graph_y = 250 + i * (graph_height + 10)
            self.graph_rects.append(pygame.Rect(
                info_panel_x,
                graph_y,
                graph_width,
                graph_height
            ))
    
    def _default_grid_render(self, rect: pygame.Rect, env_state: Dict[str, Any]):
        """
        Default grid rendering function for SimpleGridWorld environments.
        
        Args:
            rect (pygame.Rect): Rectangle area to draw the grid in
            env_state (Dict): Environment state with keys: current_pos, goal_pos, obstacles, visit_count, size
        """
        if not env_state:
            # Draw placeholder
            pygame.draw.rect(self.screen, self.colors['dark_gray'], rect)
            text = self.fonts['medium'].render("Environment Loading...", True, self.colors['white'])
            text_rect = text.get_rect(center=rect.center)
            self.screen.blit(text, text_rect)
            return
        
        # Fill background
        pygame.draw.rect(self.screen, self.colors['light_blue'], rect)
        
        # Calculate cell size to fit in the given rectangle
        cell_size = min(rect.width, rect.height) // env_state['size']
        grid_width = cell_size * env_state['size']
        grid_height = cell_size * env_state['size']
        
        # Center the grid in the rectangle
        start_x = rect.x + (rect.width - grid_width) // 2
        start_y = rect.y + (rect.height - grid_height) // 2
        
        # Draw grid lines
        for i in range(env_state['size'] + 1):
            # Vertical lines
            x = start_x + i * cell_size
            pygame.draw.line(self.screen, self.colors['gray'], 
                           (x, start_y), (x, start_y + grid_height), 1)
            # Horizontal lines
            y = start_y + i * cell_size
            pygame.draw.line(self.screen, self.colors['gray'], 
                           (start_x, y), (start_x + grid_width, y), 1)
        
        # Draw visited cells (heat map)
        visit_count = env_state.get('visit_count', {})
        max_visits = max(visit_count.values()) if visit_count else 1
        for pos, visits in visit_count.items():
            row, col = pos
            if visits > 0:
                intensity = min(255, int(255 * visits / max_visits))
                color = (255 - intensity//2, 255 - intensity//2, 255)
                cell_rect = pygame.Rect(
                    start_x + col * cell_size + 1,
                    start_y + row * cell_size + 1,
                    cell_size - 2,
                    cell_size - 2
                )
                pygame.draw.rect(self.screen, color, cell_rect)
                
                # Draw visit count if cell is large enough
                if cell_size > 30 and visits > 0:
                    visit_text = self.fonts['small'].render(str(visits), True, self.colors['black'])
                    text_rect = visit_text.get_rect(center=cell_rect.center)
                    self.screen.blit(visit_text, text_rect)
        
        # Draw obstacles
        obstacles = env_state.get('obstacles', set())
        for obs_row, obs_col in obstacles:
            cell_rect = pygame.Rect(
                start_x + obs_col * cell_size,
                start_y + obs_row * cell_size,
                cell_size,
                cell_size
            )
            pygame.draw.rect(self.screen, self.colors['red'], cell_rect)
            
            # Add 'X' if cell is large enough
            if cell_size > 20:
                x_text = self.fonts['medium'].render('X', True, self.colors['white'])
                text_rect = x_text.get_rect(center=cell_rect.center)
                self.screen.blit(x_text, text_rect)
        
        # Draw goal
        goal_pos = env_state.get('goal_pos', (0, 0))
        goal_row, goal_col = goal_pos
        goal_rect = pygame.Rect(
            start_x + goal_col * cell_size,
            start_y + goal_row * cell_size,
            cell_size,
            cell_size
        )
        pygame.draw.rect(self.screen, self.colors['green'], goal_rect)
        if cell_size > 20:
            g_text = self.fonts['medium'].render('G', True, self.colors['white'])
            text_rect = g_text.get_rect(center=goal_rect.center)
            self.screen.blit(g_text, text_rect)
        
        # Draw agent
        current_pos = env_state.get('current_pos', (0, 0))
        agent_row, agent_col = current_pos
        agent_rect = pygame.Rect(
            start_x + agent_col * cell_size,
            start_y + agent_row * cell_size,
            cell_size,
            cell_size
        )
        pygame.draw.rect(self.screen, self.colors['blue'], agent_rect)
        if cell_size > 20:
            a_text = self.fonts['medium'].render('A', True, self.colors['white'])
            text_rect = a_text.get_rect(center=agent_rect.center)
            self.screen.blit(a_text, text_rect)
    
    def _draw_info_panel(self, episode_info: Dict[str, Any], env_state: Dict[str, Any]):
        """Draw the episode information panel."""
        # Background
        pygame.draw.rect(self.screen, self.colors['white'], self.info_panel_rect)
        pygame.draw.rect(self.screen, self.colors['black'], self.info_panel_rect, 2)
        
        if not episode_info:
            return
        
        # Title
        title = self.fonts['large'].render("Episode Info", True, self.colors['black'])
        self.screen.blit(title, (self.info_panel_rect.x + 5, self.info_panel_rect.y + 5))
        
        # Information items
        y_offset = 30
        line_height = 16
        info_items = [
            f"Episode: {episode_info.get('episode', 'N/A')}",
            f"Step: {episode_info.get('step', 'N/A')}",
            f"Reward: {episode_info.get('total_reward', 0):.2f}",
            f"Epsilon: {episode_info.get('epsilon', 0):.3f}",
            f"Buffer: {episode_info.get('buffer_size', 0)}",
            f"Success: {episode_info.get('successful_episodes', 0)}",
            f"Visits: {len(env_state.get('visit_count', {})) if env_state else 0}",
            "",
            f"Action: {episode_info.get('last_action', 'None')}",
            "",
            f"Status: {episode_info.get('result', 'Training...')}"
        ]
        
        for item in info_items:
            if item:  # Skip empty strings
                text = self.fonts['small'].render(item, True, self.colors['black'])
                self.screen.blit(text, (self.info_panel_rect.x + 5, self.info_panel_rect.y + y_offset))
            y_offset += line_height
    
    def _create_matplotlib_surface(self, data: List[float], title: str, color: str, 
                                  width: int, height: int, y_label: str = "Value") -> pygame.Surface:
        """Create a matplotlib plot as a pygame surface."""
        if not data or len(data) < 2:
            # Create empty plot surface
            surface = pygame.Surface((width, height))
            surface.fill(self.colors['white'])
            
            # Draw title and "No data" message
            title_text = self.fonts['small'].render(title, True, self.colors['black'])
            no_data_text = self.fonts['small'].render("No data", True, self.colors['gray'])
            
            surface.blit(title_text, (5, 5))
            surface.blit(no_data_text, (width//2 - 30, height//2))
            return surface
        
        # Create matplotlib figure
        fig = plt.figure(figsize=(width/100, height/100), dpi=100)
        ax = fig.add_subplot(111)
        
        # Plot data
        episodes = list(range(len(data)))
        ax.plot(episodes, data, color=color, linewidth=1.0, alpha=0.8)
        
        # Add moving average if enough data
        if len(data) > 10:
            window = min(20, len(data) // 3)
            if window > 1:
                moving_avg = []
                for i in range(len(data)):
                    start_idx = max(0, i - window + 1)
                    moving_avg.append(np.mean(data[start_idx:i+1]))
                ax.plot(episodes, moving_avg, color='red', linewidth=1.5, alpha=0.9)
        
        # Styling
        ax.set_title(title, fontsize=8, fontweight='bold', pad=5)
        ax.set_xlabel('Episode', fontsize=6)
        ax.set_ylabel(y_label, fontsize=6)
        ax.grid(True, alpha=0.3, linewidth=0.5)
        ax.tick_params(labelsize=5)
        
        # Set tight layout
        fig.tight_layout(pad=0.5)
        
        # Convert to pygame surface
        canvas = agg.FigureCanvasAgg(fig)
        canvas.draw()
        renderer = canvas.get_renderer()
        raw_data = renderer.buffer_rgba()
        size = canvas.get_width_height()
        
        # Convert memoryview to bytes for pygame compatibility
        if hasattr(raw_data, 'tobytes'):
            raw_data = raw_data.tobytes()
        else:
            raw_data = bytes(raw_data)
        
        surface = pygame.image.fromstring(raw_data, size, 'RGBA')
        plt.close(fig)  # Clean up
        
        return surface
    
    def render(self, episode_info: Dict[str, Any], training_data: Dict[str, Any], 
               env_state: Optional[Dict[str, Any]] = None) -> bool:
        """
        Render the visualization window.
        
        Args:
            episode_info (Dict): Episode information (step, reward, epsilon, etc.)
            training_data (Dict): Training data with 'scores', 'losses', 'epsilon', 'steps' lists
            env_state (Dict, optional): Environment state for grid rendering
            
        Returns:
            bool: True if rendering should continue, False if window was closed
        """
        with self._render_lock:
            if not self._running:
                return False
            
            # Handle pygame events
            for event in pygame.event.get():
                if event.type == pygame.QUIT:
                    self._running = False
                    return False
            
            # Clear screen
            self.screen.fill(self.colors['background'])
            
            # Draw grid environment
            grid_render_func = self.grid_render_function or self._default_grid_render
            grid_render_func(self.grid_rect, env_state)
            
            # Draw info panel
            self._draw_info_panel(episode_info, env_state)
            
            # Draw training plots
            if training_data:
                plot_configs = [
                    ('scores', "Episode Scores", 'blue', "Score"),
                    ('losses', "Training Loss", 'red', "Loss"),
                    ('epsilon', "Epsilon Decay", 'green', "Epsilon"),
                    ('steps', "Episode Length", 'orange', "Steps")
                ]
                
                for i, (data_key, title, color, y_label) in enumerate(plot_configs[:self.num_graphs]):
                    if i < len(self.graph_rects):
                        data = training_data.get(data_key, [])
                        if data_key == 'losses':
                            # Filter out zero losses for better visualization
                            data = [l for l in data if l > 0]
                        
                        graph_surface = self._create_matplotlib_surface(
                            data, title, color, 
                            self.graph_rects[i].width, 
                            self.graph_rects[i].height, 
                            y_label
                        )
                        self.screen.blit(graph_surface, self.graph_rects[i])
            
            # Update display
            pygame.display.flip()
            self.clock.tick(30)  # 30 FPS
            
            return True
    
    def close(self):
        """Close the visualizer and clean up resources."""
        with self._render_lock:
            self._running = False
            pygame.quit()
            print("🎨 LiveTrainingVisualizer closed.")
    
    def is_running(self) -> bool:
        """Check if the visualizer is still running."""
        return self._running
    
    def get_shared_objects(self) -> Dict[str, Any]:
        """
        Get shared pygame objects for use in other rendering functions.
        
        Returns:
            Dict containing screen, clock, colors, and fonts
        """
        return {
            'screen': self.screen,
            'clock': self.clock,
            'colors': self.colors,
            'fonts': self.fonts
        }
