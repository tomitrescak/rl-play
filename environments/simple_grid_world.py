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
    
    State Representation (Position + Local Observations + Visit History):
    1. Agent position: [agentX, agentY] (2 elements, normalized 0..1)
    2. Goal relative direction flags: [isTop, isRight, isBottom, isLeft] (4 elements, binary)
       - isTop=1 if goal_row < agent_row else 0
       - isRight=1 if goal_col > agent_col else 0
       - isBottom=1 if goal_row > agent_row else 0
       - isLeft=1 if goal_col < agent_row else 0
    3. Surrounding observations within Chebyshev radius N (window size (2N+1)x(2N+1) excluding center): ((2N+1)^2 - 1) elements
       - -1.0 if there is an obstacle or boundary
       - N_visits (0, 1, 2, ...) representing visit count for that position
    Total state size: 6 + ((2N+1)^2 - 1)
    
    Actions: 0=Up, 1=Right, 2=Down, 3=Left
    
    Reward Structure:
    - +10.0 for reaching the goal
    - -5.0 for hitting an obstacle  
    - -1.0 for hitting boundary
    - -0.01 for each step (to encourage efficiency)
    - -0.1 * visit_count for revisiting previously visited positions
    - +0.0 to +0.4 based on proximity to goal (closer = higher reward)
      * Calculated as: (max_distance - current_distance) / max_distance * 0.4
      * At goal position: +0.4, at furthest corner: +0.0
    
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
        
        # Reset visit tracking
        self.visit_count = {}
        self.visit_count[self.start_pos] = 1  # Start position is visited once
        
        # startup_message(f"{self.name}🔄 Episode reset. Start: {self.start_pos}, Goal: {self.goal_pos}, Obstacles: {len(self.obstacles)}")
        return self._get_state()
    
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
        
        prev_distance = manhattan_distance(prev_pos, self.goal_pos)
        
        # Check boundaries
        if new_y < 0 or new_y >= self.size or new_x < 0 or new_x >= self.size:
            reward = -1.0  # Penalty for hitting boundary
            # Stay in current position, so distance reward is 0
            distance_reward = 0
        else:
            self.current_pos = new_pos
            new_distance = manhattan_distance(new_pos, self.goal_pos)
            
            # Update visit count for the new position
            if new_pos not in self.visit_count:
                self.visit_count[new_pos] = 0       

            # Visit penalty: penalize revisiting locations
            visit_penalty = -0.1 * (self.visit_count[new_pos] ** 2)  # No penalty for first visit

            self.visit_count[new_pos] += 1
            
            # Distance-based reward: higher reward for being closer to goal
            # Maximum Manhattan distance in size x size grid is 2 * (size - 1)
            max_distance = (self.size - 1) + (self.size - 1)
            
            # Inverse distance reward: closer = higher reward
            # Scale from 0 to 1, where 1 is at goal, 0 is furthest away
            # distance_reward = (max_distance - new_distance + 1) / max_distance
            # if new_distance > prev_distance:
            #     distance_reward = -0.05  # Small penalty for moving away from goal
            # distance_reward = (-1 if new_distance > prev_distance else 1) * (1 - (new_distance / max_distance)) * 0.1
            distance_reward = 0
            
            # Calculate main reward based on new position
            if new_pos == self.goal_pos:
                reward = 10.0  # Big reward for reaching goal!
                self.done = True
                info["success"] = True
                self.count += 1
                episode_message(f"{self.name}🎉 Goal reached!: {self.count}" )
            elif new_pos in self.obstacles:
                reward = -5.0  # Penalty for hitting obstacle
                self.done = True
                episode_message(f"{self.name}💥 Hit obstacle!")
            else:
                reward = -0.01  # Small penalty to encourage efficiency

            final = reward + distance_reward + visit_penalty
            # startup_message(f"{self.name}🔄 {final:.2f} = D {new_distance} < {prev_distance} = {distance_reward:.2f} | {reward:.2f} | V: {visit_penalty:.2f}")
            # time.sleep(0.1)  # Small delay for smoother visualization

            # Add distance reward and visit penalty to main reward
            reward += distance_reward + visit_penalty
        
        return self._get_state(), reward, self.done, info
    
    def _get_state(self):
        """
        Convert environment to state representation with position and visit history.
        
        State format: [agentX, agentY, isTop, isRight, isBottom, isLeft, surrounding observations (radius=N)]
        - Agent position (X then Y) normalized to [0, 1]
        - Goal relative direction flags are binary indicators
        - Surrounding observations within a Chebyshev radius of N ((2N+1)x(2N+1) excluding center):
          * -1.0 if there is an obstacle or boundary
          * Visit count (0, 1, 2, ...) for that position
        
        Returns:
            np.array: State vector of size 6 + ((2N+1)^2 - 1)
        """
        agent_row, agent_col = self.current_pos
        goal_row, goal_col = self.goal_pos
        
        # Normalize positions to [0, 1] range
        state = [
            agent_col / (self.size - 1),  # agentX (normalized)
            agent_row / (self.size - 1),  # agentY (normalized) 
            1 if goal_row < agent_row else 0,   # isTop
            1 if goal_col > agent_col else 0,   # isRight
            1 if goal_row > agent_row else 0,   # isBottom
            1 if goal_col < agent_col else 0,   # isLeft
        ]
        
        # Surrounding observations within radius N
        R = self.observation_radius
        offsets = [
            (dy, dx)
            for dy in range(-R, R + 1)
            for dx in range(-R, R + 1)
            if not (dy == 0 and dx == 0)
        ]
        
        for dy, dx in offsets:
            world_row = agent_row + dy
            world_col = agent_col + dx
            world_pos = (world_row, world_col)
            
            # Check if position is within bounds
            if 0 <= world_row < self.size and 0 <= world_col < self.size:
                # Check if there's an obstacle at this position
                if world_pos in self.obstacles:
                    observation = -1.0  # Obstacle
                else:
                    # Get visit count for this position (0 if never visited)
                    visit_count = self.visit_count.get(world_pos, 0)
                    observation = float(visit_count)
            else:
                # Out of bounds - treat as obstacle
                observation = -1.0
            
            state.append(observation)
        
        return np.array(state, dtype=np.float32)
    
    @property
    def observation_space_shape(self):
        """Get the shape of the observation space for the configured radius N."""
        R = self.observation_radius
        state_len = 6 + ((2 * R + 1) ** 2 - 1)
        return (state_len,)
    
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
        Extract the agent position from a state vector.
        
        Args:
            state: State observation [agentX, agentY, isTop, isRight, isBottom, isLeft, local obs]
            
        Returns:
            tuple: (row, col) denormalized position
        """
        # Note: state encodes X first (col), then Y (row)
        agent_col = int(state[0] * (self.size - 1))
        agent_row = int(state[1] * (self.size - 1))
        return (agent_row, agent_col)
    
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
