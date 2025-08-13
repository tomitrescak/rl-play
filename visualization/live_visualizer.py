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

from ddqn.environment import Environment
from utils.console_dashboard import startup_message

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
    
    def __init__(self, num_graphs: int = 4, grid_size: int = 5):
        """
        Initialize the live training visualizer.
        
        Args:
            num_graphs (int): Number of training graphs to display (default: 4)
            grid_size (int): Size of the grid environment (default: 5)
            grid_render_function (Callable): Function to render the grid environment (MANDATORY)
        """

        self.num_graphs = num_graphs
        self.grid_size = grid_size

        
        # Calculate dimensions
        self.cell_size = 80
        self.grid_width = self.grid_size * self.cell_size
        self.info_panel_width = 350  # Increased width
        self.info_panel_height = 200  
        self.graph_width = 350  # Increased width to match info panel
        self.graph_height = 150  
        self.spacing = 20

        self.demo_thread: threading.Thread | None = None
        
        # Calculate required dimensions more accurately
        right_panel_width = max(self.info_panel_width, self.graph_width)
        graphs_total_height = self.num_graphs * (self.graph_height + self.spacing)  # Add spacing between graphs
        
        # Calculate minimum height needed for all components
        min_height_needed = (
            self.spacing +                    # Top margin
            self.info_panel_height +         # Info panel
            self.spacing +                   # Gap between info and graphs
            graphs_total_height +            # All graphs with spacing
            self.spacing                     # Bottom margin
        )
        
        # Calculate window dimensions - ensure adequate space
        self.window_width = self.grid_width + (3 * self.spacing) + right_panel_width
        self.window_height = max(min_height_needed, self.grid_width + (2 * self.spacing))
        
        # Ensure minimum window size
        self.window_width = max(self.window_width, 800)
        self.window_height = max(self.window_height, 600)
        
        # Initialize pygame
        pygame.init()
        # Create window with fixed size (explicitly prevent resizing)
        self.screen = pygame.display.set_mode(
            (self.window_width, self.window_height), 
            pygame.DOUBLEBUF  # Use double buffering, no RESIZABLE flag
        )
        pygame.display.set_caption("DDQN Training - Live Visualization")
        self.clock = pygame.time.Clock()
        
        # Store original window size for reference only
        self._original_size = (self.window_width, self.window_height)
        
        startup_message(f"🎨 Window created with size: {self.window_width}x{self.window_height}")
        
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
        
        # Enforce fixed window size
        self._enforce_fixed_window_size()
        
        # Thread safety
        self._render_lock = threading.Lock()
        self._running = True
        
        startup_message(f"🎨 LiveTrainingVisualizer initialized:")
        startup_message(f"   Window size: {self.window_width}x{self.window_height}")
        startup_message(f"   Grid size: {grid_size}x{grid_size} ({self.grid_width}x{self.grid_width}px)")
        startup_message(f"   Info panel: {right_panel_width}px width")
        startup_message(f"   Graph size: {self.graph_width}x{self.graph_height}px each")
        startup_message(f"   Number of graphs: {num_graphs}")
        startup_message(f"   Fixed window sizing enabled - no runtime resizing")
    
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
        info_panel_x = self.grid_width + (2 * self.spacing)
        right_panel_width = max(self.info_panel_width, self.graph_width)
        self.info_panel_rect = pygame.Rect(
            info_panel_x,
            self.spacing,
            right_panel_width,
            self.info_panel_height
        )
        
        # Graph areas (right side, below info panel)
        graphs_start_y = self.spacing + self.info_panel_height + self.spacing
        self.graph_rects = []
        for i in range(self.num_graphs):
            graph_y = graphs_start_y + i * (self.graph_height + self.spacing)
            self.graph_rects.append(pygame.Rect(
                info_panel_x,
                graph_y,
                self.graph_width,
                self.graph_height
            ))
        
        # Verify layout fits within window dimensions
        max_x = max(rect.right for rect in [self.grid_rect, self.info_panel_rect] + self.graph_rects)
        max_y = max(rect.bottom for rect in [self.grid_rect, self.info_panel_rect] + self.graph_rects)
        
        if max_x > self.window_width or max_y > self.window_height:
            startup_message(f"⚠️ Layout validation: max_x={max_x}, max_y={max_y}, window={self.window_width}x{self.window_height}")
            # Adjust window size if needed
            self.window_width = max(self.window_width, max_x + self.spacing)
            self.window_height = max(self.window_height, max_y + self.spacing)
            startup_message(f"🔧 Window size adjusted to: {self.window_width}x{self.window_height}")

    def _draw_info_panel(self, episode_info: Dict[str, Any]):
        """Draw the episode information panel."""
        # Background
        pygame.draw.rect(self.screen, self.colors['white'], self.info_panel_rect)
        pygame.draw.rect(self.screen, self.colors['black'], self.info_panel_rect, 2)
        
        if not episode_info:
            return
        
        # Title
        title = self.fonts['large'].render("Episode Info", True, self.colors['black'])
        self.screen.blit(title, (self.info_panel_rect.x + 5, self.info_panel_rect.y + 5))
        
        # Information items with better spacing
        y_offset = 35
        line_height = 18
        info_items = [
            f"Episode: {episode_info.get('episode', 'N/A')}",
            f"Step: {episode_info.get('step', 'N/A')}",
            f"Reward: {episode_info.get('total_reward', 0):.2f}",
            f"Epsilon: {episode_info.get('epsilon', 0):.3f}",
            f"Total Success: {episode_info.get('successful_episodes', 0)}",
            f"Last 50: {episode_info.get('last_50', 0)}",
            f"Last 20: {episode_info.get('last_20', 0)}",
            "",
            
        ]
        
        for item in info_items:
            if item:  # Skip empty strings
                text = self.fonts['large'].render(item, True, self.colors['black'])
                self.screen.blit(text, (self.info_panel_rect.x + 5, self.info_panel_rect.y + y_offset))
            y_offset += line_height

        text = self.fonts['medium'].render(f"{episode_info.get('result', 'Training...')}", True, self.colors['black'])
        self.screen.blit(text, (self.info_panel_rect.x + 5, self.info_panel_rect.y + y_offset))

    def update_episode_info(self, partial_info: Dict[str, Any]):
        """
        Update episode info with partial data (only fields that have changed).
        
        Args:
            partial_info: Dictionary containing only the fields to update
        """
        if not hasattr(self, '_current_episode_info'):
            self._current_episode_info = {}
        
        # Update only the provided fields
        self._current_episode_info.update(partial_info)

    def update_and_render(self, partial_info: Dict[str, Any] = None):
        """
        Update episode info and immediately render the visualization.
        
        Args:
            partial_info: Optional dictionary containing fields to update
        """
        if partial_info:
            self.update_episode_info(partial_info)
        self._render_sync_mode()
       
    
    def _create_matplotlib_surface(self, data: List[float], title: str, color: str, 
                                  width: int, height: int, y_label: str = "Value") -> pygame.Surface:
        """Create a matplotlib plot as a pygame surface with exact dimensions."""
        if not data or len(data) < 2:
            # Create empty plot surface with exact dimensions
            surface = pygame.Surface((width, height))
            surface.fill(self.colors['white'])
            
            # Draw title and "No data" message
            title_text = self.fonts['small'].render(title, True, self.colors['black'])
            no_data_text = self.fonts['small'].render("No data", True, self.colors['gray'])
            
            surface.blit(title_text, (5, 5))
            surface.blit(no_data_text, (width//2 - 30, height//2))
            return surface
        
        # Create matplotlib figure with exact size in inches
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
        
        # Ensure surface is exactly the requested size
        if surface.get_size() != (width, height):
            surface = pygame.transform.scale(surface, (width, height))
        
        plt.close(fig)  # Clean up
        
        return surface
    
    def render(self, episode_info: Dict[str, Any], training_data: Dict[str, Any]) -> bool:
        """
        Render the visualization window with fixed sizing protection.
        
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
            
            try:
                # Check if pygame display is still valid
                if not pygame.get_init() or pygame.display.get_surface() is None:
                    self._running = False
                    return False
                
                # Enforce fixed window size
                self._enforce_fixed_window_size()
                
                # Handle pygame events - block all resize attempts
                for event in pygame.event.get():
                    if event.type == pygame.QUIT:
                        self._running = False
                        return False
                    # Ignore all resize events completely
                
                # Clear screen with fixed background
                self.screen.fill(self.colors['background'])
                
                # Draw grid environment
                if hasattr(self, '_current_frame') and self._current_frame is not None:
                    # Display the environment frame from sync mode
                    self._render_environment_frame(self._current_frame)
                elif hasattr(self, 'grid_render_function') and self.grid_render_function:
                    # Use the grid render function for async mode
                    self.grid_render_function(self.screen, self.grid_rect, self.colors, self.fonts)
                else:
                    # Draw placeholder for grid area
                    pygame.draw.rect(self.screen, self.colors['dark_gray'], self.grid_rect)
                    font = pygame.font.Font(None, 24)
                    text = font.render("Environment Loading...", True, self.colors['white'])
                    text_rect = text.get_rect(center=self.grid_rect.center)
                    self.screen.blit(text, text_rect)
                
                # Draw info panel
                self._draw_info_panel(episode_info)
                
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
                
            except pygame.error as e:
                startup_message(f"🚫 Pygame error in render: {e}")
                self._running = False
                return False
            except Exception as e:
                startup_message(f"🚫 Unexpected error in render: {e}")
                self._running = False
                return False
    
    def start_async_demo_thread(self, env: Callable, agent_ref, training_status, training_data_ref=None):
        """
        Start the asynchronous demonstration thread.
        
        Args:
            agent_ref: Dictionary containing 'agent' reference and 'episode' counter
            training_status: Dictionary with 'running' flag to control the demo loop
            env_class: Environment class to create demonstration environment (mandatory)
            training_data_ref: Optional dictionary with training metrics for live plotting
            
        Returns:
            threading.Thread: The started demo thread
        """
        import threading
        
        self.demo_thread = threading.Thread(
            target=self.run_async_demo,
            args=(env, agent_ref, training_status, training_data_ref),
            daemon=True
        )
        self.demo_thread.start()
        startup_message("🎬 Async demonstration thread started by visualizer!")
        return self.demo_thread
    
    def stop(self):
        """Stop the visualizer and close the pygame window."""
        with self._render_lock:
            self._running = False
    
    def run_async_demo(self, env_init: Environment, agent_ref, training_status, training_data_ref=None):
        """
        Continuously demonstrate the agent's current policy in a separate thread during training.
        
        Args:
            agent_ref: Dictionary containing 'agent' reference and 'episode' counter
            training_status: Dictionary with 'running' flag to control the demo loop
            training_data_ref: Optional dictionary with training metrics for live plotting
            env_class: Environment class to create demonstration environment (mandatory)
        """
        if env_init is None:
            raise ValueError("env parameter is mandatory and cannot be None")
        
        demo_env = env_init()  # Create a new environment instance
        startup_message("🎬 Starting continuous async demonstration thread...")
        
        # Create a separate environment for demonstrations
        self.grid_render_function = demo_env.render_grid  # Use the environment's render function

        demo_count = 0
        
        try:
            while training_status['running'] and self.is_running():
                try:
                    # Get current agent and episode info
                    current_agent = agent_ref['agent']
                    current_episode = agent_ref['episode']
                    
                    if current_agent is None:
                        # Wait a bit if no agent available yet
                        time.sleep(0.5)
                        continue
                    
                    demo_count += 1
                    print(f"\n🎬 [DEMO #{demo_count}] Running async demo (Training Ep {current_episode})...")
                    
                    # Run the demonstration episode
                    success = self._run_demo_episode(
                        demo_env, current_agent, current_episode, 
                        training_data_ref, training_status, demo_count
                    )
                    
                    # Brief check if training is still running before starting next demo
                    if not training_status['running'] or not self.is_running():
                        break
                        
                except pygame.error as e:
                    startup_message(f"🚫 [DEMO] Pygame error in async demonstration: {e}")
                    break
                except Exception as e:
                    startup_message(f"🚫 [DEMO] Error in async demonstration: {e}")
                    time.sleep(1.0)  # Wait before retrying
        
        except Exception as e:
            startup_message(f"🚫 [DEMO] Fatal error in async demonstration: {e}")
        
        finally:
            # Close demo environment
            # self.close()
            startup_message(f"🎬 Async demonstration thread stopped after {demo_count} demos.")
            self.close()

    def run_sync_demo(self, demo_env: Environment, agent, training_data=None, episode_num=None, close=False, max_steps=20, training_status={'running': True, 'successful_episodes': []}):
        """
        Run a single synchronous demonstration of the agent's current policy.
        
        Args:
            agent: The trained agent to demonstrate
            env_class: Environment class to create demonstration environment (mandatory)
            training_data: Optional training metrics for visualization
            episode_num: Optional episode number for display
            
        Returns:
            bool: Whether the demo completed successfully
        """
        if demo_env is None:
            raise ValueError("env parameter is mandatory and cannot be None")

        demo_env.reset();   
        
        # Create a separate environment for demonstrations
        
        self.grid_render_function = demo_env.render_grid  # Use the environment's render function
        
        try:
            # Run the demonstration episode
            success = self._run_demo_episode(
                demo_env, agent, episode_num or 0, 
                training_data, training_status, 1, 
                is_sync=True,
                max_steps=max_steps
            )
            
            result = 1 if success else 0
            training_status['successful_episodes'].append(result)
            
            # # Wait for user to close the window
            # print("🎮 Demo complete! Close the visualization window to continue...")
            # while self.is_running():
            #     try:
            #         for event in pygame.event.get():
            #             if event.type == pygame.QUIT:
            #                 self._running = False
            #                 break
            #         time.sleep(0.1)
            #     except pygame.error as e:
            #         print(f"🚫 Pygame error in event loop: {e}")
            #         break
            #     except Exception as e:
            #         print(f"🚫 Error in event loop: {e}")
            #         break
                
        except Exception as e:
            startup_message(f"🚫 Error in sync demonstration: {e}")
            
        finally:
            if close:
                self.close()
        return True
    
    def update_plots(self, episode: int, reward: float, loss: float, epsilon: float, steps: int):
        """
        Update plots with new training data (for sync mode).
        
        Args:
            episode: Current episode number
            reward: Episode reward
            loss: Training loss  
            epsilon: Current epsilon value
            steps: Number of steps in episode
        """
        # Store the training data for rendering
        if not hasattr(self, '_training_data'):
            self._training_data = {
                'scores': [],
                'losses': [],
                'epsilons': [],
                'steps': []
            }
        
        # Add new data points
        self._training_data['scores'].append(reward)
        self._training_data['losses'].append(loss)
        self._training_data['epsilons'].append(epsilon)
        self._training_data['steps'].append(steps)
        
        # Keep only last 100 episodes for responsive plotting
        if len(self._training_data['scores']) > 100:
            for key in self._training_data:
                self._training_data[key] = self._training_data[key][-100:]
        
        # Store current episode info
        self._current_episode_info = {
            'episode': episode,
            'reward': reward,
            'loss': loss,
            'epsilon': epsilon,
            'steps': steps
        }
        
        # Render the visualization
        self._render_sync_mode()
    
    def update_plots(self, reward: float, loss: float, epsilon: float, steps: int):
        """
        Update plots with new training data and detailed episode info (for sync mode).
        
        Args:
            episode: Current episode number
            reward: Episode reward
            loss: Training loss  
            epsilon: Current epsilon value
            steps: Number of steps in episode
            episode_info: Detailed episode information dict
        """
        # Store the training data for rendering
        if not hasattr(self, '_training_data'):
            self._training_data = {
                'scores': [],
                'losses': [],
                'epsilons': [],
                'steps': []
            }
        
        # Add new data points
        self._training_data['scores'].append(reward)
        self._training_data['losses'].append(loss)
        self._training_data['epsilons'].append(epsilon)
        self._training_data['steps'].append(steps)
        
        # Keep only last 100 episodes for responsive plotting
        if len(self._training_data['scores']) > 100:
            for key in self._training_data:
                self._training_data[key] = self._training_data[key][-100:]
        
        # Render the visualization
        self._render_sync_mode()

    def update_environment_frame(self, frame):
        """
        Update the environment frame for sync mode visualization.
        
        Args:
            frame: RGB array from environment.render(mode='rgb_array')
        """
        self._current_frame = frame
        self._render_sync_mode()
        
    def render_environment_state(self, env):
        """
        Render environment state directly (for environments without rgb_array support).
        
        Args:
            env: Environment instance to render
        """
        # Create a temporary surface for rendering
        if hasattr(env, 'render_grid'):
            temp_surface = pygame.Surface((400, 400))
            temp_rect = pygame.Rect(0, 0, 400, 400)
            fonts = {
                'small': pygame.font.Font(None, 16),
                'medium': pygame.font.Font(None, 24),
                'large': pygame.font.Font(None, 32)
            }
            
            # Use the environment's render_grid method
            env.render_grid(temp_surface, temp_rect, self.colors, fonts)
            
            # Convert to RGB array
            frame = pygame.surfarray.array3d(temp_surface).swapaxes(0, 1)
            self._current_frame = frame
    
    def _render_sync_mode(self):
        """Render the visualization in sync mode."""
        if not hasattr(self, '_current_episode_info'):
            return
            
        training_data = getattr(self, '_training_data', {
            'scores': [], 'losses': [], 'epsilons': [], 'steps': []
        })
        
        # Render the visualization
        self.render(self._current_episode_info, training_data)

    def _run_demo_episode(self, demo_env: Environment, agent, episode_num, training_data_ref, training_status, demo_count, is_sync=False, max_steps=20):
        """
        Common method to run a single demonstration episode.
        
        Args:
            demo_env: Environment instance for demonstrations
            agent: Agent to demonstrate
            episode_num: Current episode number
            training_data_ref: Training data for visualization
            training_status: Status dictionary
            demo_count: Demo counter for logging
            is_sync: Whether this is a synchronous demo (allows manual window closing)
            
        Returns:
            bool: Whether the demo was successful
        """
        # Run demonstration episode
        state = demo_env.reset()
        total_reward = 0
        demo_steps = 0
        
        # Create base episode info (static information that doesn't change during episode)
        successful_episodes = training_status.get('successful_episodes', [])

        # Set base episode info once
        self.update_episode_info({
            'episode': episode_num,
            'epsilon': agent.epsilon,
            'buffer_size': len(agent.replay_buffer) if hasattr(agent, 'replay_buffer') else 0,
            "successful_episodes": f"{np.sum(successful_episodes):.0f}",
            "last_50": f"{np.sum(successful_episodes[-50:]):.0f} / 50 ({np.mean(successful_episodes[-50:]) * 100:.1f}%)",
            "last_20": f"{np.sum(successful_episodes[-20:]):.0f} / 20 ({np.mean(successful_episodes[-20:]) * 100:.1f}%)",
        })
        
        # Initial dynamic info
        self.update_episode_info({
            'step': 0,
            'total_reward': 0.0,
            'last_action': 'Starting Demo',
            'loss': 0.0,
            'result': 'Demonstrating current policy...'
        })
        
        # Get current training data for visualization
        current_training_data = None
        if training_data_ref:
            if isinstance(training_data_ref, dict):
                current_training_data = {
                    'scores': training_data_ref.get('scores', []).copy(),
                    'losses': training_data_ref.get('losses', []).copy(),
                    'epsilon': training_data_ref.get('epsilon', []).copy(),
                    'steps': training_data_ref.get('steps', []).copy()
                }
            else:
                current_training_data = training_data_ref
        
        while demo_steps < demo_env.max_steps:
            # Agent acts greedily (no exploration)
            action = agent.act(state, training=False)
            
            # Take action
            state, reward, done, _ = demo_env.step(action)
            total_reward += reward
            demo_steps += 1
            
            # Create result text
            if done and reward > 5:
                result_text = f"Step {demo_steps}: GOAL REACHED! (+{reward:.1f})"
            elif done:
                result_text = f"Step {demo_steps}: Episode ended ({reward:.1f})"
            else:
                result_text = f"Step {demo_steps}: {demo_env.actions_names[action]}"
            
            # Update only the dynamic info that changes each step
            self.update_episode_info({
                'step': demo_steps,
                'total_reward': total_reward,
                'last_action': demo_env.actions_names[action],
                'result': result_text
            })
            
            # Render with visualizer
            if not self.render(self._current_episode_info, current_training_data):
                if is_sync:
                    return False
                training_status['running'] = False
                return False
            
            time.sleep(0.15)  # Step delay
            
            if done:
                break
        
        # Show final result
        success = total_reward > 5
        final_result = f"Demo Complete! Score: {total_reward:.2f} - {'✅ SUCCESS!' if success else '❌ Failed'}"
        
        # Final update
        self.update_episode_info({'result': final_result})
        
        # Final render - show result for a bit
        for _ in range(15):  # Show result for ~0.5 seconds
            if not self.render(self._current_episode_info, current_training_data):
                if is_sync:
                    return False
                training_status['running'] = False
                return False
            time.sleep(0.033)
        
        startup_message(f"🎬 [DEMO #{demo_count}] Episode {episode_num}: {total_reward:.2f} in {demo_steps} steps - {'✅' if success else '❌'}")
        return success

    def close(self):
        """Close the visualizer and clean up resources."""
        with self._render_lock:
            self._running = False
            try:
                if pygame.get_init() and pygame.display.get_surface() is not None:
                    pygame.quit()
                startup_message("🎨 LiveTrainingVisualizer closed.")
            except pygame.error as e:
                startup_message(f"🚫 Pygame error during close: {e}")
            except Exception as e:
                startup_message(f"🚫 Error during close: {e}")
    
    def is_running(self) -> bool:
        """Check if the visualizer is still running."""
        if not self._running:
            return False
        
        # Also check if pygame is still valid
        try:
            return pygame.get_init() and pygame.display.get_surface() is not None
        except pygame.error:
            self._running = False
            return False
    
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
    
    def _enforce_fixed_window_size(self):
        """Ensure the window maintains its fixed size and cannot be resized."""
        try:
            current_size = self.screen.get_size()
            if current_size != (self.window_width, self.window_height):
                # Recreate the display with fixed size
                self.screen = pygame.display.set_mode(
                    (self.window_width, self.window_height), 
                    pygame.DOUBLEBUF  # No RESIZABLE flag
                )
                startup_message(f"🔒 Window size enforced: {self.window_width}x{self.window_height}")
                return True
            return False
        except pygame.error as e:
            startup_message(f"🚫 Error enforcing window size: {e}")
            return False
    
    def _render_environment_frame(self, frame):
        """
        Render an environment frame (RGB array) to the grid area.
        
        Args:
            frame: RGB array from environment.render(mode='rgb_array')
        """
        if frame is None:
            return
            
        try:
            # Convert frame to pygame surface
            frame_surface = pygame.surfarray.make_surface(frame.swapaxes(0, 1))
            
            # Scale to fit grid area while maintaining aspect ratio
            frame_rect = frame_surface.get_rect()
            
            # Calculate scaling to fit within grid_rect
            scale_x = self.grid_rect.width / frame_rect.width
            scale_y = self.grid_rect.height / frame_rect.height
            scale = min(scale_x, scale_y)
            
            new_width = int(frame_rect.width * scale)
            new_height = int(frame_rect.height * scale)
            
            # Scale the surface
            scaled_surface = pygame.transform.scale(frame_surface, (new_width, new_height))
            
            # Center in grid area
            x_offset = (self.grid_rect.width - new_width) // 2
            y_offset = (self.grid_rect.height - new_height) // 2
            
            blit_rect = pygame.Rect(
                self.grid_rect.x + x_offset,
                self.grid_rect.y + y_offset,
                new_width,
                new_height
            )
            
            self.screen.blit(scaled_surface, blit_rect)
            
        except Exception as e:
            # Fallback to black rectangle if frame rendering fails
            pygame.draw.rect(self.screen, (0, 0, 0), self.grid_rect)
            # Draw error text
            font = pygame.font.Font(None, 24)
            error_text = font.render("Frame Render Error", True, (255, 255, 255))
            text_rect = error_text.get_rect(center=self.grid_rect.center)
            self.screen.blit(error_text, text_rect)
