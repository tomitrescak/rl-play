from time import time
from ddqn.environment import Environment
import numpy as np
import pygame

from utils.console_dashboard import episode_message, startup_message
from experiment import config


class SimpleGridWorld(Environment):
    """
    A simple grid world environment for learning DDQN with partial observability.
    
    The agent (A) starts at a random position and must reach a random goal (G).
    There are obstacles (X) that end the episode with negative reward.
    Obstacles are randomly positioned at the start of each episode and never
    overlap with the start or goal positions.
    
    Coordinate System: All positions use (row, col) format consistently:
    - Positions are stored as (row, col) tuples
    - Actions: 0=Up (row-1), 1=Right (col+1), 2=Down (row+1), 3=Left (col-1)
    
    State Representation (Hybrid Grid + Vector Format):
    - Grid: (2N+1, 2N+1, 2) matrix where N = observation_radius
      * Channel 0: obstacles/boundaries (-1) and visit counts (0+)
      * Channel 1: goal indicator (1 if goal is at this position, 0 otherwise)
    - Vector: [dx_to_goal, dy_to_goal, distance_to_goal, prev_action_onehot] (8 elements)
      * dx_to_goal, dy_to_goal: normalized direction to goal [-1,1] (col_diff, row_diff)
      * distance_to_goal: normalized Manhattan distance [0,1]
      * prev_action_onehot: 5-element one-hot vector for previous action (up,right,down,left,none)
    
    Actions: 0=Up, 1=Right, 2=Down, 3=Left
    
    Reward Structure (Potential-Based Shaping + Enhanced Exploration):
    - Environment rewards:
      * +5.0 for reaching the goal (episode ends)
      * -0.01 per step (time pressure)
      * -0.5 for invalid move (hitting boundary/obstacle)
    - Potential-based shaping: r_shaping = γ*Φ(s') - Φ(s)
      * Φ(s) = -Manhattan_distance(agent_pos, goal_pos)
      * γ = 0.95 (discount factor)
      * Preserves optimal policy while accelerating learning
    - Enhanced exploration system (prevents looping):
      * First visit: +0.1 exploration bonus
      * Early revisits (2-3): -0.05 * visit_count penalty
      * Frequent revisits (4+): -0.1 * (visit_count - 3)^1.5 penalty
      * Unexplored neighbor bonus: +0.02 per unexplored adjacent cell
    - Total reward: r = r_env + r_shaping + r_exploration + r_neighbor_bonus
    
    Options:
    - boundary_only (bool): If True, start and goal are restricted to boundary cells only.
    - observation_radius (int): Chebyshev radius N for local observation window.
    """
    
    def __init__(self, name="", size=config['grid_size'], num_obstacles=config['num_obstacles'], observation_radius=config['observation_radius'], boundary_only=config['boundary_only']):
        """Initialize the grid world environment.
        
        Args:
            name (str): Optional name prefix for dashboard messages.
            size (int): Grid size (size x size).
            num_obstacles (int): Number of obstacles to place per episode.
            observation_radius (int): Chebyshev radius N for local observation window.
            boundary_only (bool): Restrict start/goal to boundary cells only when True.
        """
        super().__init__("SimpleGridWorld")  # Call parent constructor
        
        self.size = size
        self.num_obstacles = num_obstacles
        self.count = 0
        self.name = name
        self.observation_radius = observation_radius
        self.boundary_only = boundary_only
        
        # Generate a valid world (start, goal, obstacles) with a guaranteed path
        self._initialize_valid_world()
        
        # Current state
        self.current_pos = self.start_pos
        self.done = False
        
        # Visit tracking for reward shaping
        self.visit_count = {}  # Dictionary to track visit counts for each position
        self.visit_count[self.start_pos] = 1  # Start position is visited once
        
        # Pygame setup for visualization
        pygame.init()
        self.cell_size = 80
        self.window_size = self.size * self.cell_size
        self.screen = pygame.display.set_mode((self.window_size, self.window_size))
        pygame.display.set_caption("DDQN GridWorld")
        self.clock = pygame.time.Clock()
        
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
        startup_message(f"{self.name}🌍 SimpleGridWorld Environment Created!")
        startup_message(f"{self.name}📍 Start: {self.start_pos}, Goal: {self.goal_pos}")
        startup_message(f"{self.name}🚧 Obstacles: {self.obstacles}")
        startup_message(f"{self.name}🎮 Pygame window opened for visualization")
    
    def _randomize_start_and_goal(self):
        """Pick random, distinct start and goal positions. Optionally restrict to boundary cells only."""
        import random
        
        # Candidate positions
        if self.boundary_only:
            # Collect boundary positions: row==0 or row==size-1 or col==0 or col==size-1
            candidate_positions = [
                (r, c)
                for r in range(self.size)
                for c in range(self.size)
                if r == 0 or r == self.size - 1 or c == 0 or c == self.size - 1
            ]
        else:
            candidate_positions = [
                (r, c)
                for r in range(self.size)
                for c in range(self.size)
            ]
        
        # Ensure we have at least two candidates; otherwise fall back to all cells
        if len(candidate_positions) < 2:
            candidate_positions = [
                (r, c)
                for r in range(self.size)
                for c in range(self.size)
            ]
        
        self.start_pos = random.choice(candidate_positions)
        remaining = [p for p in candidate_positions if p != self.start_pos]
        # If remaining is empty (degenerate tiny grid), allow same cell; otherwise choose distinct goal
        self.goal_pos = random.choice(remaining) if remaining else self.start_pos
    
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

    def _is_within_bounds(self, pos):
        r, c = pos
        return 0 <= r < self.size and 0 <= c < self.size

    def _has_path(self, start, goal, obstacles):
        """Breadth-first search to check if a path exists from start to goal avoiding obstacles."""
        if start == goal:
            return True
        from collections import deque
        visited = set()
        q = deque([start])
        visited.add(start)
        while q:
            r, c = q.popleft()
            for dr, dc in [(-1, 0), (0, 1), (1, 0), (0, -1)]:
                nr, nc = r + dr, c + dc
                nxt = (nr, nc)
                if not self._is_within_bounds(nxt):
                    continue
                if nxt in obstacles or nxt in visited:
                    continue
                if nxt == goal:
                    return True
                visited.add(nxt)
                q.append(nxt)
        return False

    def _initialize_valid_world(self, max_attempts: int = 200):
        """Generate start, goal and obstacles ensuring a valid path exists. Regenerates until connected or fallback."""
        attempts = 0
        while attempts < max_attempts:
            self._randomize_start_and_goal()
            obstacles = self._generate_random_obstacles()
            if self._has_path(self.start_pos, self.goal_pos, obstacles):
                self.obstacles = obstacles
                return
            attempts += 1
            # startup_message(f"{self.name}⚠️ Recreating world {attempts}/{max_attempts} attempt.")
        # Fallback: keep start/goal and clear obstacles to guarantee a path
        self.obstacles = set()
        startup_message(f"{self.name}⚠️ Failed to create a connected world after {max_attempts} attempts. Falling back to no obstacles.")

    def reset(self):
        """Reset environment to starting state and randomize start, goal, and obstacles."""
        # Generate new random start/goal/obstacles with a guaranteed path
        self._initialize_valid_world()
        
        # Set current state
        self.current_pos = self.start_pos
        self.done = False
        
        # Reset previous action for state representation
        self.prev_action = 4  # Initialize to 'none' action
        
        # Reset visit tracking
        self.visit_count = {}
        self.visit_count[self.start_pos] = 1  # Start position is visited once
        
        # startup_message(f"{self.name}🔄 Episode reset. Start: {self.start_pos}, Goal: {self.goal_pos}, Obstacles: {len(self.obstacles)}")
        return self._get_state()
    
     # Helper function for Manhattan distance
    def manhattan_distance(self, pos1, pos2):
        return abs(pos1[0] - pos2[0]) + abs(pos1[1] - pos2[1])
    
    def _get_state(self):
        # Egocentric view: channels = [obstacle/boundary, unseen(=1)/seen(=0)]
        r = self.observation_radius
        H, W = 2*r+1, 2*r+1
        obs_ch = np.zeros((H, W), dtype=np.float32)
        vis_ch = np.zeros((H, W), dtype=np.float32)

        goal_pos = self.goal_pos
        
        # current_pos is (row, col)
        current_row, current_col = self.current_pos
        
        for dr in range(-r, r+1):
            for dc in range(-r, r+1):
                world_row = current_row + dr
                world_col = current_col + dc
                world_pos = (world_row, world_col)
                
                if not (0 <= world_row < self.size and 0 <= world_col < self.size):
                    obs_ch[dr+r, dc+r] = 1.0  # boundary as obstacle
                    vis_ch[dr+r, dc+r] = 0.0
                else:
                    obs_ch[dr+r, dc+r] = 1.0 if world_pos in self.obstacles else 5.0 if world_pos == goal_pos else 0.0
                    vis_ch[dr+r, dc+r] = 1.0 if self.visit_count.get(world_pos, 0) == 0 else 0.0

        # goal-relative features (normalized)
        # goal_pos and current_pos are both (row, col)
        goal_row, goal_col = self.goal_pos
        dr_to_goal = (goal_row - current_row) / (self.size - 1)  # row difference
        dc_to_goal = (goal_col - current_col) / (self.size - 1)  # col difference
        d = self.manhattan_distance(self.current_pos, self.goal_pos) / (2*(self.size-1))
        vec = np.array([dc_to_goal, dr_to_goal, d], dtype=np.float32)

        # prev action one-hot (5: up,down,left,right,none)
        pa = np.zeros(5, dtype=np.float32)
        prev_action = getattr(self, 'prev_action', 4)  # Default to 'none' action if not set
        pa[prev_action] = 1.0
        vec = np.concatenate([vec, pa], axis=0)  # length = 8

        grid_obs = np.stack([obs_ch, vis_ch], axis=-1)

        return {'grid': grid_obs, 'vector': vec}
    
    def step(self, action):
        """
        Take an action in the environment.
        
        Args:
            action (int): 0=Up, 1=Right, 2=Down, 3=Left
            
        Returns:
            tuple: (next_state, reward, done, info)
        """
        info = { "success": False }
        
        if self.done:
            return self._get_state(), 0, True, info
        
        # Store previous action for state representation
        self.prev_action = action
        
        # Store previous position for potential-based shaping
        prev_pos = self.current_pos
        
        # Define action effects (row_delta, col_delta)
        actions = {0: (-1, 0), 1: (0, 1), 2: (1, 0), 3: (0, -1)}
        dr, dc = actions[action]
        
        # Calculate new position (current_pos is (row, col))
        current_row, current_col = self.current_pos
        new_row = current_row + dr
        new_col = current_col + dc
        new_pos = (new_row, new_col)
        
        # Potential function: Φ(s) = -Manhattan distance to goal
        phi_prev = -self.manhattan_distance(prev_pos, self.goal_pos)
        
        # Check for invalid moves (boundaries or obstacles)
        if (new_row < 0 or new_row >= self.size or new_col < 0 or new_col >= self.size or 
            new_pos in self.obstacles):
            # Invalid move: stay in current position
            r_env = -0.5  # Penalty for invalid move
            r_shaping = 0  # No shaping since we didn't move
            
            # Still apply exploration penalty for staying in same place
            current_visit_count = self.visit_count.get(self.current_pos, 0)
            if current_visit_count <= 3:
                r_int = -0.02 * current_visit_count  # Small penalty for repeated invalid moves
            else:
                r_int = -0.05 * (current_visit_count - 3) ** 1.2  # Growing penalty
            
            reward = r_env + r_shaping + r_int
            
            if new_pos in self.obstacles:
                episode_message(f"{self.name}💥 Hit obstacle!")
            
        else:
            # Valid move: update position
            self.current_pos = new_pos
            
            # Update visit count for the new position
            if new_pos not in self.visit_count:
                self.visit_count[new_pos] = 0
            self.visit_count[new_pos] += 1
            
            # Calculate potential for new state
            phi_new = -self.manhattan_distance(new_pos, self.goal_pos)
            
            # Environment reward
            if new_pos == self.goal_pos:
                r_env = 5.0  # Reward for reaching goal
                self.done = True
                info["success"] = True
                self.count += 1
                episode_message(f"{self.name}🎉 Goal reached!: {self.count}")
            else:
                r_env = -0.01  # Small time pressure penalty per step
            
            # Potential-based shaping: r_shaping = γ*Φ(s') - Φ(s)
            # Using γ = 0.95 (same as agent's discount factor)
            r_shaping = 0.95 * phi_new - phi_prev
            
            # Enhanced exploration reward system to prevent looping
            visit_count = self.visit_count[new_pos]
            
            if visit_count == 1:
                # First visit: large exploration bonus
                r_exploration = 0.1
            elif visit_count <= 3:
                # Early revisits: small penalty
                r_exploration = -0.05 * visit_count
            else:
                # Frequent revisits: strong penalty (exponential)
                r_exploration = -0.1 * (visit_count - 3) ** 1.5
            
            # Count unexplored neighbors to encourage exploration
            unexplored_neighbors = 0
            for dr, dc in [(-1, 0), (0, 1), (1, 0), (0, -1)]:
                neighbor_pos = (new_pos[0] + dr, new_pos[1] + dc)
                if (0 <= neighbor_pos[0] < self.size and 0 <= neighbor_pos[1] < self.size and
                    neighbor_pos not in self.obstacles and 
                    self.visit_count.get(neighbor_pos, 0) == 0):
                    unexplored_neighbors += 1
            
            # Bonus for moving near unexplored areas
            r_neighbor_bonus = 0.02 * unexplored_neighbors
            
            # Total exploration reward
            r_int = r_exploration + r_neighbor_bonus
            
            # Total reward
            reward = r_env + r_shaping + r_int
            
            # Optional debug info (uncomment to see reward breakdown)
            # if visit_count <= 3 or visit_count % 5 == 0:  # Show for early visits or every 5th visit
            #     episode_message(f"{self.name}🏆 Reward breakdown: env={r_env:.3f}, shaping={r_shaping:.3f}, explore={r_exploration:.3f}, neighbor={r_neighbor_bonus:.3f}, total={reward:.3f}")
        
        return self._get_state(), reward, self.done, info
    
    def _get_state1(self):
        """
        Convert environment to state representation with grid matrix + vector.
        
        State format: 
        - Grid: (2N+1, 2N+1, 2) matrix where:
          * Channel 0: obstacles/boundaries (-1) and visit counts (0+)
          * Channel 1: goal indicator (1 if goal is at this position, 0 otherwise)
        - Vector: [dx_to_goal, dy_to_goal, distance_to_goal, isTop, isRight, isBottom, agentX, agentY] (8 elements)
        
        Returns:
            dict: {'grid': grid_matrix, 'vector': vector_state}
        """
        agent_row, agent_col = self.current_pos
        goal_row, goal_col = self.goal_pos
        
        R = self.observation_radius
        grid_size = 2 * R + 1
        
        # Initialize grid matrix (grid_size, grid_size, 2)
        grid = np.zeros((grid_size, grid_size, 2), dtype=np.float32)
        
        # Fill grid around agent
        for i in range(grid_size):
            for j in range(grid_size):
                # Convert grid coordinates to world coordinates
                world_row = agent_row + (i - R)
                world_col = agent_col + (j - R)
                world_pos = (world_row, world_col)
                
                # Channel 0: obstacles/boundaries and visit counts
                if 0 <= world_row < self.size and 0 <= world_col < self.size:
                    if world_pos in self.obstacles:
                        grid[i, j, 0] = -1.0  # Obstacle
                    else:
                        # Visit count for this position
                        visit_count = self.visit_count.get(world_pos, 0)
                        grid[i, j, 0] = float(visit_count)
                else:
                    grid[i, j, 0] = -1.0  # Out of bounds
                
                # Channel 1: goal indicator
                if world_row == goal_row and world_col == goal_col:
                    grid[i, j, 1] = 1.0
                else:
                    grid[i, j, 1] = 0.0
        
        # Create vector state
        dc_to_goal = goal_col - agent_col  # column difference (horizontal)
        dr_to_goal = goal_row - agent_row  # row difference (vertical)
        distance_to_goal = abs(dc_to_goal) + abs(dr_to_goal)  # Manhattan distance
        
        vector = np.array([
            dc_to_goal / self.size,       # dx_to_goal (normalized)
            dr_to_goal / self.size,       # dy_to_goal (normalized)
            distance_to_goal / (2 * self.size),  # distance_to_goal (normalized)
            1 if goal_row < agent_row else 0,   # isTop
            1 if goal_col > agent_col else 0,   # isRight
            1 if goal_row > agent_row else 0,   # isBottom
            agent_col / (self.size - 1),  # agentX (normalized)
            agent_row / (self.size - 1),  # agentY (normalized)
        ], dtype=np.float32)
        
        return {'grid': grid, 'vector': vector}
    
    @property
    def observation_space_shape(self):
        """Get the shape of the observation space for the configured radius N."""
        R = self.observation_radius
        grid_size = 2 * R + 1
        return {
            'grid': (grid_size, grid_size, 2),
            'vector': (8,)
        }
    
    @property
    def action_space_size(self):
        """Get the size of the action space."""
        # 4 actions: Up, Right, Down, Left
        return 4
    
    def get_valid_actions(self, pos=None):
        """
        Get list of valid actions from the current position (or specified position).
        
        Args:
            pos (tuple, optional): Position to check, in (row, col). If None, uses current position.
            
        Returns:
            list: List of valid action indices [0=Up, 1=Right, 2=Down, 3=Left]
        """

        names = ["Up", "Right", "Down", "Left"]

        if pos is None:
            pos = self.current_pos
        
        # Positions are stored and expected as (row, col)
        row, col = pos
        valid_actions = []
        
        # Check each action for boundary violations
        if row > 0:  # Can move up
            valid_actions.append(0)
        if col < self.size - 1:  # Can move right
            valid_actions.append(1)
        if row < self.size - 1:  # Can move down
            valid_actions.append(2)
        if col > 0:  # Can move left
            valid_actions.append(3)

        # episode_message(f"{self.name}🔍 Valid actions from [{row},{col}]: {', '.join([names[i] for i in valid_actions])}")
        # time.sleep(1)  # Small delay for smoother visualization
        
        return valid_actions
    

    
    def extract_agent_position_from_state(self, state):
        """
        Extract the agent position from a state observation.
        
        Args:
            state: State observation dict with 'grid' and 'vector' keys
            
        Returns:
            tuple: (row, col) denormalized position
        """
        return self.current_pos
    
    def close(self):
        """Close the pygame window."""
        # pygame.quit()
        pass
    
    def render_grid(self, screen, rect, colors, fonts):
        """
        Render the SimpleGridWorld environment grid.
        
        Args:
            screen: pygame screen surface
            rect (pygame.Rect): Rectangle area to draw the grid in
            colors (Dict): Color dictionary
            fonts (Dict): Font dictionary
        """
        # Get current environment state
        env_state = {
            'current_pos': self.current_pos,
            'goal_pos': self.goal_pos,
            'obstacles': self.obstacles,
            'visit_count': self.visit_count,
            'size': self.size
        }
        
        if not env_state:
            # Draw placeholder
            pygame.draw.rect(screen, colors['dark_gray'], rect)
            text = fonts['medium'].render("Environment Loading...", True, colors['white'])
            text_rect = text.get_rect(center=rect.center)
            screen.blit(text, text_rect)
            return
        
        # Fill background
        pygame.draw.rect(screen, colors['light_blue'], rect)
        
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
            pygame.draw.line(screen, colors['gray'], 
                           (x, start_y), (x, start_y + grid_height), 1)
            # Horizontal lines
            y = start_y + i * cell_size
            pygame.draw.line(screen, colors['gray'], 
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
                pygame.draw.rect(screen, color, cell_rect)
                
                # Draw visit count if cell is large enough
                if cell_size > 30 and visits > 0:
                    visit_text = fonts['small'].render(str(visits), True, colors['black'])
                    text_rect = visit_text.get_rect(center=cell_rect.center)
                    screen.blit(visit_text, text_rect)
        
        # Draw obstacles
        obstacles = env_state.get('obstacles', set())
        for obs_row, obs_col in obstacles:
            cell_rect = pygame.Rect(
                start_x + obs_col * cell_size,
                start_y + obs_row * cell_size,
                cell_size,
                cell_size
            )
            pygame.draw.rect(screen, colors['red'], cell_rect)
            
            # Add 'X' if cell is large enough
            if cell_size > 20:
                x_text = fonts['medium'].render('X', True, colors['white'])
                text_rect = x_text.get_rect(center=cell_rect.center)
                screen.blit(x_text, text_rect)
        
        # Draw goal
        goal_pos = env_state.get('goal_pos', (0, 0))
        goal_row, goal_col = goal_pos
        goal_rect = pygame.Rect(
            start_x + goal_col * cell_size,
            start_y + goal_row * cell_size,
            cell_size,
            cell_size
        )
        pygame.draw.rect(screen, colors['green'], goal_rect)
        if cell_size > 20:
            g_text = fonts['medium'].render('G', True, colors['white'])
            text_rect = g_text.get_rect(center=goal_rect.center)
            screen.blit(g_text, text_rect)
        
        # Draw agent
        current_pos = env_state.get('current_pos', (0, 0))
        agent_row, agent_col = current_pos
        agent_rect = pygame.Rect(
            start_x + agent_col * cell_size,
            start_y + agent_row * cell_size,
            cell_size,
            cell_size
        )
        pygame.draw.rect(screen, colors['blue'], agent_rect)
        if cell_size > 20:
            a_text = fonts['medium'].render('A', True, colors['white'])
            text_rect = a_text.get_rect(center=agent_rect.center)
            screen.blit(a_text, text_rect)
