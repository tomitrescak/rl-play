import time
import keras
from environments.simple_grid_world import SimpleGridWorld
from ddqn import DDQNAgent
from visualization.live_visualizer import LiveTrainingVisualizer
from experiment import config

def visualize_loaded_model(model_path):
    """
    Load a trained model and run visualization-only demonstration.
    
    Args:
        model_path (str): Path to the trained model file
    """
    print(f"🎮 Loading model from: {model_path}")



    keras.config.enable_unsafe_deserialization()
    
    # Initialize environment
    env = SimpleGridWorld(
        size=config["demo_grid_size"], 
        num_obstacles=config["demo_obstacles"], 
        observation_radius=config["observation_radius"], 
        boundary_only=config["boundary_only"]
    )

    # Create agent with same configuration as training
    agent = DDQNAgent(
        state_size=env.observation_space_shape[0], 
        action_size=env.action_space_size, 
        learning_rate=0.003, 
        grid_size=env.size,
        environment=env,
        use_gpu=True  # Default to True for GPU usage if available
    )
    
    # Load the model
    try:
        agent.load_model(model_path)
        print("✅ Model loaded successfully!")
    except Exception as e:
        print(f"❌ Error loading model: {e}")
        if "Lambda" in str(e) and "output_shape" in str(e):
            print("🔧 This appears to be a model saved before the Lambda layer fix.")
            print("💡 To fix this:")
            print("   1. Retrain and save a new model with the current code")
            print("   2. The current network uses custom layers that are compatible with loading")
            print("   3. Or, try training a new model with: python simple_ddqn_learning.py --episodes 200")
        elif "No such file" in str(e) or "cannot find" in str(e).lower():
            print("📁 Make sure the model file exists and the path is correct.")
            print("💡 Check that both '_main.keras' and '_target.keras' files exist.")
        else:
            print("🔍 Make sure the model file exists and was saved correctly.")
            print(f"🗂️  Looking for files: {model_path}_main.keras and {model_path}_target.keras")
        return
    
    # Create visualizer and run demonstration
    visualizer = LiveTrainingVisualizer(
        num_graphs=4, 
        grid_size=env.size
    )
    
    print("🎬 Starting visualization of loaded model...")
    print("📊 The visualizer will show the trained agent in action")
    print("🎯 Close the window or press Ctrl+C to exit.")
    
    try:
        # Create dummy training data for the visualizer
        dummy_training_data = {
            'scores': [],  # Dummy score to show the agent is trained
            'losses': [],   # Dummy loss
            'epsilon': [], # Low epsilon indicates trained agent
            'steps': []      # Dummy step count
            
        }

        training_status = {'running': True, 'successful_episodes': []}
        episode_num = 1
        # Run synchronous demonstration      

        while True:
            visualizer.run_sync_demo(
                env,
                agent=agent,
                training_data=dummy_training_data,
                training_status=training_status,
                episode_num=episode_num,
                max_steps=config["demo_steps_per_episode"],
            )
            episode_num += 1
            time.sleep(1)  # Small delay to prevent busy-waiting
        
        print("✅ Visualization completed!")
        
    except KeyboardInterrupt:
        print("\n⏹️ Visualization stopped by user.")
    except Exception as e:
        print(f"❌ Error during visualization: {e}")
        print("This might be due to pygame or display issues.")
    finally:
        try:
            env.close()
            visualizer.close()
        except Exception:
            pass
        print("🎬 Visualization session ended.")