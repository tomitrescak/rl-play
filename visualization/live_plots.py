# live_plots.py
import time
from collections import deque
from multiprocessing import Process, Queue
import os

# Set matplotlib backend to non-interactive for file saving
import matplotlib
matplotlib.use('Agg')  # Use Agg backend for file output only
    
import matplotlib.pyplot as plt


def plotter_proc(q: Queue, max_points: int = 1000):
    """
    Process function that runs the matplotlib plotting in a separate process.
    Creates plot images and saves them to files for viewing.
    
    Args:
        q: Queue to receive plot data
        max_points: Maximum number of points to keep in memory for responsive plotting
    """
    try:
        print(f"🎨 Plotting process started with backend: {matplotlib.get_backend()}")
        
        # Create output directory for plots
        plot_dir = "results/live_plots"
        os.makedirs(plot_dir, exist_ok=True)
        
        # Create HTML viewer for browser-based viewing
        html_path = create_html_plot_viewer("live_training_plots.png", plot_dir)
        print(f"🌐 HTML plot viewer created at: {html_path}")
        print("💡 Open this HTML file in a browser for auto-refreshing plots!")
        
        # Deques to cap history and keep plots responsive
        ep = deque(maxlen=max_points)
        rew = deque(maxlen=max_points)
        loss = deque(maxlen=max_points)
        eps = deque(maxlen=max_points)
        steps = deque(maxlen=max_points)

        running = True
        update_count = 0
        last_save_time = 0
        
        while running:
            # Drain the queue quickly to keep up with training
            while not q.empty():
                msg = q.get()
                if msg == "__quit__":
                    running = False
                    break

                # Expecting: {"episode": int, "reward": float, "loss": float, "epsilon": float, "steps": int}
                ep.append(msg["episode"])
                rew.append(msg.get("reward", float("nan")))
                loss.append(msg.get("loss", float("nan")))
                eps.append(msg.get("epsilon", float("nan")))
                steps.append(msg.get("steps", float("nan")))
                
                update_count += 1
                if update_count % 10 == 0:  # Debug info every 10 updates
                    print(f"🎨 Plot updated: Episode {msg['episode']}, Total updates: {update_count}")

            # Only create/save plots every few seconds to avoid overwhelming the system
            current_time = time.time()
            if len(ep) > 0 and (current_time - last_save_time) > 2.0:  # Update every 2 seconds
                last_save_time = current_time
                
                # Create figure with 4 subplots
                fig, axs = plt.subplots(2, 2, figsize=(15, 10))
                (ax1, ax2), (ax3, ax4) = axs

                ax1.set_title("Episode Reward", fontsize=12, fontweight='bold')
                ax2.set_title("Training Loss", fontsize=12, fontweight='bold')
                ax3.set_title("Epsilon Decay", fontsize=12, fontweight='bold')
                ax4.set_title("Steps per Episode", fontsize=12, fontweight='bold')

                # Plot data
                episodes = list(ep)
                
                # Plot raw data
                ax1.plot(episodes, list(rew), 'b-', alpha=0.7, linewidth=1, label='Episode Reward')
                ax2.plot(episodes, list(loss), 'r-', alpha=0.7, linewidth=1, label='Training Loss')
                ax3.plot(episodes, list(eps), 'g-', alpha=0.7, linewidth=1, label='Epsilon')
                ax4.plot(episodes, list(steps), 'orange', alpha=0.7, linewidth=1, label='Steps')

                # Calculate and plot moving averages if enough data
                if len(episodes) > 10:
                    window = min(20, len(episodes))
                    
                    def moving_average(data, window):
                        if len(data) < window:
                            return list(data)
                        result = []
                        for i in range(len(data)):
                            start_idx = max(0, i - window + 1)
                            result.append(sum(data[start_idx:i+1]) / (i - start_idx + 1))
                        return result
                    
                    rew_ma = moving_average(list(rew), window)
                    loss_ma = moving_average(list(loss), window)
                    eps_ma = moving_average(list(eps), window)
                    steps_ma = moving_average(list(steps), window)
                    
                    ax1.plot(episodes, rew_ma, 'b-', linewidth=2, alpha=0.9, label=f'MA({window})')
                    ax2.plot(episodes, loss_ma, 'r-', linewidth=2, alpha=0.9, label=f'MA({window})')
                    ax3.plot(episodes, eps_ma, 'g-', linewidth=2, alpha=0.9, label=f'MA({window})')
                    ax4.plot(episodes, steps_ma, 'orange', linewidth=2, alpha=0.9, label=f'MA({window})')

                # Formatting
                for ax in (ax1, ax2, ax3, ax4):
                    ax.grid(True, alpha=0.3)
                    ax.legend()
                    ax.set_xlabel("Episode")

                ax1.set_ylabel("Reward")
                ax2.set_ylabel("Loss")
                ax3.set_ylabel("Epsilon")
                ax4.set_ylabel("Steps")

                fig.suptitle("DDQN Training - Live Metrics", fontsize=16, fontweight='bold')
                fig.tight_layout()
                plt.subplots_adjust(top=0.93)
                
                # Save the plot
                plot_path = os.path.join(plot_dir, "live_training_plots.png")
                plt.savefig(plot_path, dpi=100, bbox_inches='tight')
                plt.close(fig)  # Close to free memory
                
                print(f"📊 Plot saved to: {plot_path}")
                
                # Create HTML viewer for the plot
                create_html_plot_viewer(plot_path, plot_dir)
            
            time.sleep(0.1)  # Small delay to prevent excessive CPU usage

        print("🎨 Plotting process terminated")
        
    except Exception as e:
        print(f"🚫 Error in plotting process: {e}")
        import traceback
        traceback.print_exc()


def create_html_plot_viewer(plot_path: str, output_dir: str):
    """Create a simple HTML file that auto-refreshes to show the latest plot."""
    html_content = f'''
<!DOCTYPE html>
<html>
<head>
    <title>DDQN Training - Live Plots</title>
    <meta http-equiv="refresh" content="3">
    <style>
        body {{
            font-family: Arial, sans-serif;
            text-align: center;
            background-color: #f0f0f0;
            margin: 0;
            padding: 20px;
        }}
        h1 {{
            color: #333;
        }}
        img {{
            max-width: 100%;
            height: auto;
            border: 2px solid #333;
            border-radius: 10px;
            box-shadow: 0 4px 8px rgba(0,0,0,0.1);
        }}
        .info {{
            margin: 20px;
            padding: 10px;
            background-color: #e8f4fd;
            border-radius: 5px;
            display: inline-block;
        }}
    </style>
</head>
<body>
    <h1>🤖 DDQN Training - Live Metrics</h1>
    <div class="info">
        <p>📈 This page auto-refreshes every 3 seconds to show the latest training plots</p>
        <p>🎯 Training in progress... Watch the metrics update in real-time!</p>
    </div>
    <img src="live_training_plots.png" alt="Training Plots" onerror="this.style.display='none'">
    <div class="info">
        <p>💡 If no image appears, training may not have started yet or plots are being generated</p>
    </div>
</body>
</html>
'''
    
    html_path = os.path.join(output_dir, "live_plots.html")
    with open(html_path, 'w') as f:
        f.write(html_content)
    
    return html_path


class LivePlots:
    """
    Live plotting system using a separate process for real-time training visualization.
    
    This creates matplotlib plots in a separate process to avoid blocking the main
    training loop and provides smooth real-time visualization of training metrics.
    """
    
    def __init__(self, max_points: int = 1000):
        """
        Initialize the live plotting system.
        
        Args:
            max_points: Maximum number of data points to keep in memory for responsive plotting
        """
        print(f"🎨 Initializing LivePlots with backend: {matplotlib.get_backend()}")
        print("📊 Live plots will be saved to: results/live_plots/live_training_plots.png")
        print("💡 You can open this file in an image viewer that auto-refreshes to see live updates!")
        
        self.q = Queue()
        self.p = Process(target=plotter_proc, args=(self.q, max_points), daemon=True)
        self.p.start()
        print("🎨 Live plots started in separate process")
        
        # Give the process a moment to start up
        time.sleep(0.5)

    def update(self, episode: int, reward=None, loss=None, epsilon=None, steps=None):
        """
        Update the live plots with new data.
        
        Args:
            episode: Current episode number
            reward: Episode reward/score
            loss: Training loss
            epsilon: Current epsilon value
            steps: Number of steps in the episode
        """
        try:
            self.q.put({
                "episode": episode,
                "reward": float(reward) if reward is not None else float("nan"),
                "loss": float(loss) if loss is not None else float("nan"),
                "epsilon": float(epsilon) if epsilon is not None else float("nan"),
                "steps": int(steps) if steps is not None else 0,
            })
        except Exception as e:
            # Silently handle queue errors to avoid breaking training
            pass

    def close(self):
        """Close the live plotting system."""
        try:
            self.q.put("__quit__")
            self.p.join(timeout=3)
            if self.p.is_alive():
                self.p.terminate()
            print("🎨 Live plots closed")
        except Exception as e:
            print(f"⚠️ Error closing live plots: {e}")


# --- Example usage with your training loop ---
if __name__ == "__main__":
    import random

    plots = LivePlots(max_points=500)

    try:
        for ep in range(1, 201):
            # ... run your episode here ...
            # Collect whatever stats you have:
            reward = random.uniform(10, 200)         # replace with real episode return
            loss = random.uniform(0.1, 1.0)          # replace with real training loss
            epsilon = max(0.05, 1.0 - ep/200)        # replace with your epsilon
            steps = random.randint(50, 300)          # replace with real step count

            # Send to the plotting process
            plots.update(episode=ep, reward=reward, loss=loss, epsilon=epsilon, steps=steps)

            # Simulate time per episode
            time.sleep(0.02)

    finally:
        plots.close()
