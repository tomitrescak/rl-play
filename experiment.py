config = {
    # Grid world
    "observation_radius": 2,  # Chebyshev radius N for local observation window
    "num_obstacles": 20,  # Number of obstacles per episode
    "grid_size": 8,  # Size of the grid world
    "boundary_only": False,  # Start and goal can be anywhere in the grid
    "max_episode_steps": 30,  # Maximum steps per episode
    
    # Demo
    "demo_steps_per_episode": 30,
    "demo_grid_size": 8,
    "demo_obstacles": 16,

    # Network configuration
    "network_type": "dense",  # Network type for the agent
    "hidden_layers": [512, 256, 128, 64],  # Hidden layers for the agent's neural network

    # General Configuration
    "target_success_rate": 0.99,  # Target success rate for early stopping
    "episodes": 1000,  # Maximum number of episodes to run
    
}