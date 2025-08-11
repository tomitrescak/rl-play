#!/usr/bin/env python3
"""
Test script to verify that the valid action logic has been moved to SimpleGridWorld.
"""

import numpy as np
import random
from environments.simple_grid_world import SimpleGridWorld
from ddqn import SimpleDDQNAgent

def test_valid_actions():
    """Test the valid action functionality."""
    print("🧪 Testing valid action functionality...")
    
    # Create environment
    env = SimpleGridWorld(size=5)
    
    # Test get_valid_actions for different positions
    test_positions = [
        (0, 0),    # Top-left corner
        (4, 4),    # Bottom-right corner
        (2, 2),    # Middle
        (0, 2),    # Left edge
        (4, 2),    # Right edge
    ]
    
    for pos in test_positions:
        valid_actions = env.get_valid_actions(pos)
        action_names = ['Up', 'Right', 'Down', 'Left']
        valid_names = [action_names[i] for i in valid_actions]
        print(f"Position {pos}: Valid actions = {valid_actions} ({', '.join(valid_names)})")
    
    # Test sampling from valid actions
    print("\n🎲 Testing random valid action sampling...")
    for pos in test_positions:
        for _ in range(3):  # Sample 3 times
            valid_actions = env.get_valid_actions(pos)
            if valid_actions:
                action = random.choice(valid_actions)
                action_name = ['Up', 'Right', 'Down', 'Left'][action]
                print(f"Position {pos}: Random action = {action} ({action_name})")
            else:
                print(f"Position {pos}: No valid actions available")
    
    # Test agent with environment reference
    print("\n🤖 Testing agent with environment reference...")
    agent = SimpleDDQNAgent(
        state_size=12,
        action_size=4,
        learning_rate=0.001,
        grid_size=env.size,
        environment=env,
        use_gpu=False  # Use CPU for testing to avoid GPU setup issues
    )
    
    # Create a test state
    state = env.reset()
    
    # Test agent action selection (set epsilon to 1 for exploration testing)
    agent.epsilon = 1.0  # Force exploration
    print("Testing exploration (epsilon=1.0):")
    for _ in range(5):
        action = agent.act(state, training=True)
        action_name = ['Up', 'Right', 'Down', 'Left'][action]
        agent_pos = env.extract_agent_position_from_state(state)
        valid_actions = env.get_valid_actions(agent_pos)
        is_valid = action in valid_actions
        print(f"Agent at {agent_pos}: chose action {action} ({action_name}) - {'✅ Valid' if is_valid else '❌ Invalid'}")
    
    # Test exploitation (epsilon=0)
    agent.epsilon = 0.0
    print("\nTesting exploitation (epsilon=0.0):")
    for _ in range(3):
        action = agent.act(state, training=True)
        action_name = ['Up', 'Right', 'Down', 'Left'][action]
        agent_pos = env.extract_agent_position_from_state(state)
        valid_actions = env.get_valid_actions(agent_pos)
        is_valid = action in valid_actions
        print(f"Agent at {agent_pos}: chose action {action} ({action_name}) - {'✅ Valid' if is_valid else '❌ Invalid'}")
    
    print("\n✅ Valid action functionality test completed!")

if __name__ == "__main__":
    test_valid_actions()
