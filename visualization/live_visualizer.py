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
from experiment import config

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
        
        print(f"🎨 Window created with size: {self.window_width}x{self.window_height}")
        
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
        
        print(f"🎨 LiveTrainingVisualizer initialized:")
        print(f"   Window size: {self.window_width}x{self.window_height}")
        print(f"   Grid size: {grid_size}x{grid_size} ({self.grid_width}x{self.grid_width}px)")
        print(f"   Info panel: {right_panel_width}px width")
        print(f"   Graph size: {self.graph_width}x{self.graph_height}px each")
        print(f"   Number of graphs: {num_graphs}")
        print(f"   Fixed window sizing enabled - no runtime resizing")
    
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
            print(f"⚠️ Layout validation: max_x={max_x}, max_y={max_y}, window={self.window_width}x{self.window_height}")
            # Adjust window size if needed
            self.window_width = max(self.window_width, max_x + self.spacing)
            self.window_height = max(self.window_height, max_y + self.spacing)
            print(f"🔧 Window size adjusted to: {self.window_width}x{self.window_height}")
    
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
    
    def render(self, episode_info: Dict[str, Any], training_data: Dict[str, Any], 
               env_state: Optional[Dict[str, Any]] = None) -> bool:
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
                
                # Draw grid environment using the provided render function
                # Pass the current environment state to the render function
                #if env_state:
                #    self.grid_render_function(self.screen, self.grid_rect, self.colors, self.fonts, env_state)
                #else:
                self.grid_render_function(self.screen, self.grid_rect, self.colors, self.fonts)
                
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
                
            except pygame.error as e:
                print(f"🚫 Pygame error in render: {e}")
                self._running = False
                return False
            except Exception as e:
                print(f"🚫 Unexpected error in render: {e}")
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
            args=(env, agent_ref, training_status, training_data_ref, config['max_episode_steps']),
            daemon=True
        )
        self.demo_thread.start()
        print("🎬 Async demonstration thread started by visualizer!")
        return self.demo_thread
    
    def stop(self):
        """Stop the visualizer and close the pygame window."""
        with self._render_lock:
            self._running = False
    
    def run_async_demo(self, env_init: Environment, agent_ref, training_status, training_data_ref=None, max_steps=20):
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
        print("🎬 Starting continuous async demonstration thread...")
        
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
                        training_data_ref, training_status, demo_count,
                        max_steps=max_steps
                    )
                    
                    # Brief check if training is still running before starting next demo
                    if not training_status['running'] or not self.is_running():
                        break
                        
                except pygame.error as e:
                    print(f"🚫 [DEMO] Pygame error in async demonstration: {e}")
                    break
                except Exception as e:
                    print(f"🚫 [DEMO] Error in async demonstration: {e}")
                    time.sleep(1.0)  # Wait before retrying
        
        except Exception as e:
            print(f"🚫 [DEMO] Fatal error in async demonstration: {e}")
        
        finally:
            # Close demo environment
            # self.close()
            print(f"🎬 Async demonstration thread stopped after {demo_count} demos.")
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
            print(f"🚫 Error in sync demonstration: {e}")
            
        finally:
            if close:
                self.close()
        return True
    
    def _run_demo_episode(self, demo_env, agent, episode_num, training_data_ref, training_status, demo_count, is_sync=False, max_steps=20):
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
        
        # Create episode info
        successful_episodes = training_status.get('successful_episodes', [])
        episode_info = {
            'episode': episode_num,
            'step': 0,
            'total_reward': 0.0,
            'last_action': 'Starting Demo',
            'epsilon': agent.epsilon,
            'loss': 0.0,
            'buffer_size': len(agent.replay_buffer) if hasattr(agent, 'replay_buffer') else 0,
            "successful_episodes": f"{np.sum(successful_episodes):.0f}",
            "last_50": f"{np.sum(successful_episodes[-50:]):.0f} / 50 ({np.mean(successful_episodes[-50:]) * 100:.1f}%)",
            "last_20": f"{np.sum(successful_episodes[-20:]):.0f} / 20 ({np.mean(successful_episodes[-20:]) * 100:.1f}%)",
            'result': 'Demonstrating current policy...'
        }
        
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
        
        # Environment state for visualization
        env_state = {
            'current_pos': demo_env.current_pos,
            'goal_pos': demo_env.goal_pos,
            'obstacles': demo_env.obstacles,
            'visit_count': demo_env.visit_count,
            'size': demo_env.size
        }
        
        # Initial render
        if not self.render(episode_info, current_training_data, env_state):
            if is_sync:
                return False
            training_status['running'] = False
            return False
        
        time.sleep(0.5)  # Brief pause to see initial state
        
        # Run episode
        actions_names = ['Up', 'Right', 'Down', 'Left']
        while demo_steps < max_steps:
            # Agent acts greedily (no exploration)
            action = agent.act(state, training=False)
            
            # Take action
            state, reward, done, _ = demo_env.step(action)
            total_reward += reward
            demo_steps += 1
            
            # Update episode info
            if done and reward > 5:
                result_text = f"Step {demo_steps}: GOAL REACHED! (+{reward:.1f})"
            elif done:
                result_text = f"Step {demo_steps}: Episode ended ({reward:.1f})"
            else:
                result_text = f"Step {demo_steps}: {actions_names[action]}"
            
            episode_info.update({
                'step': demo_steps,
                'total_reward': total_reward,
                'last_action': actions_names[action],
                'result': result_text
            })
            
            # Update environment state with current demo environment state
            env_state.update({
                'current_pos': demo_env.current_pos,
                'goal_pos': demo_env.goal_pos,
                'obstacles': demo_env.obstacles,
                'visit_count': demo_env.visit_count,
                'size': demo_env.size
            })
            
            # Render with visualizer
            if not self.render(episode_info, current_training_data, env_state):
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
        episode_info.update({'result': final_result})
        
        # Final render - show result for a bit
        for _ in range(15):  # Show result for ~0.5 seconds
            if not self.render(episode_info, current_training_data, env_state):
                if is_sync:
                    return False
                training_status['running'] = False
                return False
            time.sleep(0.033)
        
        print(f"🎬 [DEMO #{demo_count}] Episode {episode_num}: {total_reward:.2f} in {demo_steps} steps - {'✅' if success else '❌'}")
        return success

    def close(self):
        """Close the visualizer and clean up resources."""
        with self._render_lock:
            self._running = False
            try:
                if pygame.get_init() and pygame.display.get_surface() is not None:
                    pygame.quit()
                print("🎨 LiveTrainingVisualizer closed.")
            except pygame.error as e:
                print(f"🚫 Pygame error during close: {e}")
            except Exception as e:
                print(f"🚫 Error during close: {e}")
    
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
                print(f"🔒 Window size enforced: {self.window_width}x{self.window_height}")
                return True
            return False
        except pygame.error as e:
            print(f"🚫 Error enforcing window size: {e}")
            return False
