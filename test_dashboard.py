#!/usr/bin/env python3
"""
Test script for the new textual-based dashboard with proper layout.
"""

import time
import threading
from utils.console_dashboard import init_dashboard, start_dashboard, stop_dashboard
from utils.console_dashboard import startup_message, training_stats, episode_message

def _feeder():
    """Background feeder that enqueues messages while the dashboard runs on the main thread."""
    # Give dashboard time to start
    time.sleep(2)

    # Add startup messages (left panel)
    startup_message("🚀 Starting DDQN Training System")
    startup_message("💻 CPU: Intel i7-9700K detected")
    startup_message("🎮 GPU: NVIDIA RTX 3080 available")
    startup_message("📊 TensorFlow 2.19.0 loaded successfully")
    startup_message("🎯 Environment: SimpleGridWorld initialized")
    startup_message("🔧 Neural network architecture configured")
    startup_message("⚙️ Hyperparameters loaded from config")

    time.sleep(2)

    # Add training stats (top right panel)
    training_stats({
        "Episode": 1,
        "Total Steps": 250,
        "Epsilon": 0.95,
        "Learning Rate": 0.001,
        "Loss": 0.0234,
        "Reward": 15.5,
        "Success Rate": 0.85
    })

    time.sleep(1)

    # Add episode messages (bottom right panel)
    episode_message("🎮 Episode 1 started")
    episode_message("Agent spawned at position (0, 0)")
    episode_message("Action: RIGHT, Reward: 0.1")
    episode_message("Action: DOWN, Reward: 0.1")
    episode_message("Action: RIGHT, Reward: 0.1")
    episode_message("✅ Goal reached! Episode complete")

    time.sleep(2)

    # Simulate training progress with lots of messages to test scrolling
    for episode in range(2, 10):
        training_stats({
            "Episode": episode,
            "Total Steps": 250 * episode,
            "Epsilon": max(0.1, 0.95 - (episode * 0.02)),
            "Learning Rate": 0.001,
            "Loss": max(0.001, 0.0234 - (episode * 0.001)),
            "Reward": 15.5 + (episode * 2.3),
            "Success Rate": min(1.0, 0.85 + (episode * 0.03))
        })

        episode_message(f"🎮 Episode {episode} started")
        episode_message(f"Agent exploring with epsilon: {max(0.1, 0.95 - (episode * 0.02)):.3f}")

        # Simulate multiple actions per episode
        actions = ["UP", "RIGHT", "DOWN", "LEFT", "UP", "RIGHT"]
        for i, action in enumerate(actions):
            episode_message(f"Step {i+1}: Action {action}, Reward: {0.1 + i*0.05:.2f}")
            time.sleep(0.2)

        episode_message(f"✅ Episode {episode} complete - Total Reward: {15.5 + (episode * 2.3):.1f}")

        # Add some startup messages to test left panel scrolling
        if episode % 3 == 0:
            startup_message(f"📝 System checkpoint {episode}: Memory usage optimal")
            startup_message(f"🔄 Network weights updated at episode {episode}")

        time.sleep(0.5)

    # Add many more messages to really test the scrolling
    for i in range(20):
        startup_message(f"📝 Log entry {i+10}: Training metrics collected")
        episode_message(f"📈 Progress update {i+1}: Model performance improving")
        time.sleep(0.1)

    # Final training stats update
    training_stats({
        "Episode": 25,
        "Total Steps": 6250,
        "Epsilon": 0.1,
        "Learning Rate": 0.001,
        "Loss": 0.0045,
        "Reward": 78.9,
        "Success Rate": 0.97
    })


def test_dashboard():
    """Test the textual dashboard with sample messages."""
    print("🧪 Testing Textual Dashboard with proper layout...")

    # Initialize dashboard
    init_dashboard()

    # Start feeder thread first, so it can push messages while the app runs
    feeder = threading.Thread(target=_feeder, daemon=True)
    feeder.start()

    print("✅ Dashboard starting on main thread. Press q or Ctrl+C to quit.")

    try:
        # Start dashboard on main thread (blocks)
        start_dashboard()
    except KeyboardInterrupt:
        print("\n🛑 Stopping dashboard test...")
    finally:
        stop_dashboard()
        feeder.join(timeout=1)
        print("✅ Dashboard test completed!")


if __name__ == "__main__":
    test_dashboard()
