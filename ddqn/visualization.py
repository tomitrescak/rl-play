"""
Visualization utilities for DDQN training and results.
Provides comprehensive plotting and analysis tools.
"""
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from typing import Dict, Any, List, Optional, Tuple
import os
from pathlib import Path

# Optional pygame import for real-time visualization
try:
    from .pygame_visualizer import EnvironmentVisualizer, PygameVisualizer
    PYGAME_AVAILABLE = True
except ImportError:
    PYGAME_AVAILABLE = False
    print("Pygame not available. Real-time visualization disabled.")


class Visualization:
    """
    Comprehensive visualization suite for DDQN training analysis.
    """
    
    def __init__(self, save_path: str = "plots", style: str = "seaborn-v0_8"):
        """
        Initialize visualization settings.
        
        Args:
            save_path: Directory to save plots
            style: Matplotlib style to use
        """
        self.save_path = Path(save_path)
        self.save_path.mkdir(exist_ok=True)
        
        # Set style
        plt.style.use('default')  # Use default style as fallback
        sns.set_palette("husl")
        
        # Figure settings
        self.figsize = (12, 8)
        self.dpi = 300
        
        # Color palette
        self.colors = {
            'primary': '#2E86AB',
            'secondary': '#A23B72',
            'success': '#F18F01',
            'warning': '#C73E1D',
            'info': '#593E2C',
            'light': '#F5F5F5',
            'dark': '#2C3E50'
        }
    
    def plot_training_progress(
        self,
        metrics: Dict[str, Any],
        save_name: str = "training_progress",
        show: bool = True
    ):
        """
        Plot comprehensive training progress.
        
        Args:
            metrics: Training metrics dictionary
            save_name: Name for saved plot
            show: Whether to display the plot
        """
        fig, axes = plt.subplots(2, 2, figsize=(15, 10))
        fig.suptitle('DDQN Training Progress', fontsize=16, fontweight='bold')
        
        # Episode rewards
        axes[0, 0].plot(metrics['episode_rewards'], alpha=0.7, color=self.colors['primary'])
        if len(metrics['episode_rewards']) > 10:
            # Moving average
            window = min(100, len(metrics['episode_rewards']) // 10)
            moving_avg = self._moving_average(metrics['episode_rewards'], window)
            axes[0, 0].plot(moving_avg, color=self.colors['secondary'], linewidth=2, 
                           label=f'Moving Average ({window})')
            axes[0, 0].legend()
        
        axes[0, 0].set_title('Episode Rewards')
        axes[0, 0].set_xlabel('Episode')
        axes[0, 0].set_ylabel('Total Reward')
        axes[0, 0].grid(True, alpha=0.3)
        
        # Episode lengths
        axes[0, 1].plot(metrics['episode_lengths'], alpha=0.7, color=self.colors['success'])
        if len(metrics['episode_lengths']) > 10:
            window = min(100, len(metrics['episode_lengths']) // 10)
            moving_avg = self._moving_average(metrics['episode_lengths'], window)
            axes[0, 1].plot(moving_avg, color=self.colors['warning'], linewidth=2,
                           label=f'Moving Average ({window})')
            axes[0, 1].legend()
        
        axes[0, 1].set_title('Episode Lengths')
        axes[0, 1].set_xlabel('Episode')
        axes[0, 1].set_ylabel('Steps')
        axes[0, 1].grid(True, alpha=0.3)
        
        # Training loss
        if metrics['loss_history']:
            axes[1, 0].plot(metrics['loss_history'], alpha=0.7, color=self.colors['warning'])
            if len(metrics['loss_history']) > 100:
                window = min(1000, len(metrics['loss_history']) // 10)
                moving_avg = self._moving_average(metrics['loss_history'], window)
                axes[1, 0].plot(moving_avg, color=self.colors['dark'], linewidth=2,
                               label=f'Moving Average ({window})')
                axes[1, 0].legend()
            
            axes[1, 0].set_title('Training Loss')
            axes[1, 0].set_xlabel('Training Step')
            axes[1, 0].set_ylabel('Loss')
            axes[1, 0].grid(True, alpha=0.3)
            axes[1, 0].set_yscale('log')
        else:
            axes[1, 0].text(0.5, 0.5, 'No loss data available', 
                           ha='center', va='center', transform=axes[1, 0].transAxes)
        
        # Epsilon decay
        if metrics['epsilon_history']:
            axes[1, 1].plot(metrics['epsilon_history'], color=self.colors['info'])
            axes[1, 1].set_title('Exploration (Epsilon) Decay')
            axes[1, 1].set_xlabel('Episode')
            axes[1, 1].set_ylabel('Epsilon')
            axes[1, 1].grid(True, alpha=0.3)
        else:
            axes[1, 1].text(0.5, 0.5, 'No epsilon data available', 
                           ha='center', va='center', transform=axes[1, 1].transAxes)
        
        plt.tight_layout()
        
        if save_name:
            plt.savefig(self.save_path / f"{save_name}.png", dpi=self.dpi, bbox_inches='tight')
        
        if show:
            plt.show()
        else:
            plt.close()
    
    def plot_reward_distribution(
        self,
        rewards: List[float],
        save_name: str = "reward_distribution",
        show: bool = True
    ):
        """
        Plot reward distribution analysis.
        
        Args:
            rewards: List of episode rewards
            save_name: Name for saved plot
            show: Whether to display the plot
        """
        fig, axes = plt.subplots(1, 2, figsize=(12, 5))
        
        # Histogram
        axes[0].hist(rewards, bins=50, alpha=0.7, color=self.colors['primary'], edgecolor='black')
        axes[0].axvline(np.mean(rewards), color=self.colors['secondary'], linestyle='--', 
                       linewidth=2, label=f'Mean: {np.mean(rewards):.2f}')
        axes[0].axvline(np.median(rewards), color=self.colors['warning'], linestyle='--', 
                       linewidth=2, label=f'Median: {np.median(rewards):.2f}')
        axes[0].set_title('Reward Distribution')
        axes[0].set_xlabel('Episode Reward')
        axes[0].set_ylabel('Frequency')
        axes[0].legend()
        axes[0].grid(True, alpha=0.3)
        
        # Box plot
        axes[1].boxplot(rewards, patch_artist=True, 
                       boxprops=dict(facecolor=self.colors['primary'], alpha=0.7))
        axes[1].set_title('Reward Statistics')
        axes[1].set_ylabel('Episode Reward')
        axes[1].grid(True, alpha=0.3)
        
        # Add statistics text
        stats_text = f"""
        Mean: {np.mean(rewards):.2f}
        Std: {np.std(rewards):.2f}
        Min: {np.min(rewards):.2f}
        Max: {np.max(rewards):.2f}
        Q25: {np.percentile(rewards, 25):.2f}
        Q75: {np.percentile(rewards, 75):.2f}
        """
        axes[1].text(1.1, 0.5, stats_text, transform=axes[1].transAxes, 
                    verticalalignment='center', bbox=dict(boxstyle="round,pad=0.3", 
                    facecolor=self.colors['light'], alpha=0.8))
        
        plt.tight_layout()
        
        if save_name:
            plt.savefig(self.save_path / f"{save_name}.png", dpi=self.dpi, bbox_inches='tight')
        
        if show:
            plt.show()
        else:
            plt.close()
    
    def plot_q_values_analysis(
        self,
        q_values_history: List[float],
        save_name: str = "q_values_analysis",
        show: bool = True
    ):
        """
        Plot Q-values analysis over training.
        
        Args:
            q_values_history: History of average Q-values
            save_name: Name for saved plot
            show: Whether to display the plot
        """
        if not q_values_history:
            print("No Q-values data available for plotting")
            return
        
        fig, axes = plt.subplots(1, 2, figsize=(12, 5))
        
        # Q-values over time
        axes[0].plot(q_values_history, color=self.colors['primary'], alpha=0.7)
        if len(q_values_history) > 100:
            window = min(1000, len(q_values_history) // 10)
            moving_avg = self._moving_average(q_values_history, window)
            axes[0].plot(moving_avg, color=self.colors['secondary'], linewidth=2,
                        label=f'Moving Average ({window})')
            axes[0].legend()
        
        axes[0].set_title('Average Q-Values Over Training')
        axes[0].set_xlabel('Training Step')
        axes[0].set_ylabel('Average Q-Value')
        axes[0].grid(True, alpha=0.3)
        
        # Q-values distribution
        axes[1].hist(q_values_history, bins=50, alpha=0.7, color=self.colors['success'], 
                    edgecolor='black')
        axes[1].axvline(np.mean(q_values_history), color=self.colors['warning'], 
                       linestyle='--', linewidth=2, label=f'Mean: {np.mean(q_values_history):.3f}')
        axes[1].set_title('Q-Values Distribution')
        axes[1].set_xlabel('Average Q-Value')
        axes[1].set_ylabel('Frequency')
        axes[1].legend()
        axes[1].grid(True, alpha=0.3)
        
        plt.tight_layout()
        
        if save_name:
            plt.savefig(self.save_path / f"{save_name}.png", dpi=self.dpi, bbox_inches='tight')
        
        if show:
            plt.show()
        else:
            plt.close()
    
    def plot_comparison(
        self,
        results_dict: Dict[str, Dict[str, Any]],
        metric: str = 'episode_rewards',
        save_name: str = "comparison",
        show: bool = True
    ):
        """
        Compare multiple training runs or algorithms.
        
        Args:
            results_dict: Dictionary of {name: metrics} for comparison
            metric: Metric to compare ('episode_rewards', 'episode_lengths', etc.)
            save_name: Name for saved plot
            show: Whether to display the plot
        """
        plt.figure(figsize=self.figsize)
        
        colors = list(self.colors.values())
        
        for i, (name, metrics) in enumerate(results_dict.items()):
            if metric in metrics and metrics[metric]:
                data = metrics[metric]
                color = colors[i % len(colors)]
                
                # Plot raw data with transparency
                plt.plot(data, alpha=0.3, color=color)
                
                # Plot moving average
                if len(data) > 10:
                    window = min(100, len(data) // 10)
                    moving_avg = self._moving_average(data, window)
                    plt.plot(moving_avg, color=color, linewidth=2, label=name)
        
        plt.title(f'Comparison: {metric.replace("_", " ").title()}')
        plt.xlabel('Episode' if 'episode' in metric else 'Step')
        plt.ylabel(metric.replace('_', ' ').title())
        plt.legend()
        plt.grid(True, alpha=0.3)
        
        if save_name:
            plt.savefig(self.save_path / f"{save_name}.png", dpi=self.dpi, bbox_inches='tight')
        
        if show:
            plt.show()
        else:
            plt.close()
    
    def plot_hyperparameter_sensitivity(
        self,
        results: Dict[str, Dict[str, Any]],
        parameter_name: str,
        save_name: str = "hyperparameter_sensitivity",
        show: bool = True
    ):
        """
        Plot hyperparameter sensitivity analysis.
        
        Args:
            results: Dictionary of {parameter_value: metrics}
            parameter_name: Name of the parameter being analyzed
            save_name: Name for saved plot
            show: Whether to display the plot
        """
        param_values = []
        mean_rewards = []
        std_rewards = []
        
        for param_val, metrics in results.items():
            if 'episode_rewards' in metrics and metrics['episode_rewards']:
                param_values.append(float(param_val))
                rewards = metrics['episode_rewards']
                # Use last 100 episodes for final performance
                final_rewards = rewards[-100:] if len(rewards) >= 100 else rewards
                mean_rewards.append(np.mean(final_rewards))
                std_rewards.append(np.std(final_rewards))
        
        # Sort by parameter value
        sorted_indices = np.argsort(param_values)
        param_values = np.array(param_values)[sorted_indices]
        mean_rewards = np.array(mean_rewards)[sorted_indices]
        std_rewards = np.array(std_rewards)[sorted_indices]
        
        plt.figure(figsize=self.figsize)
        plt.errorbar(param_values, mean_rewards, yerr=std_rewards, 
                    marker='o', capsize=5, capthick=2, linewidth=2,
                    color=self.colors['primary'], ecolor=self.colors['secondary'])
        
        plt.title(f'Hyperparameter Sensitivity: {parameter_name}')
        plt.xlabel(parameter_name)
        plt.ylabel('Mean Episode Reward (Last 100 Episodes)')
        plt.grid(True, alpha=0.3)
        
        if save_name:
            plt.savefig(self.save_path / f"{save_name}.png", dpi=self.dpi, bbox_inches='tight')
        
        if show:
            plt.show()
        else:
            plt.close()
    
    def create_training_dashboard(
        self,
        metrics: Dict[str, Any],
        save_name: str = "training_dashboard",
        show: bool = True
    ):
        """
        Create a comprehensive training dashboard.
        
        Args:
            metrics: Complete training metrics
            save_name: Name for saved plot
            show: Whether to display the plot
        """
        fig = plt.figure(figsize=(20, 12))
        gs = fig.add_gridspec(3, 4, hspace=0.3, wspace=0.3)
        
        # Episode rewards
        ax1 = fig.add_subplot(gs[0, :2])
        ax1.plot(metrics['episode_rewards'], alpha=0.7, color=self.colors['primary'])
        if len(metrics['episode_rewards']) > 10:
            window = min(100, len(metrics['episode_rewards']) // 10)
            moving_avg = self._moving_average(metrics['episode_rewards'], window)
            ax1.plot(moving_avg, color=self.colors['secondary'], linewidth=2)
        ax1.set_title('Episode Rewards')
        ax1.set_xlabel('Episode')
        ax1.set_ylabel('Total Reward')
        ax1.grid(True, alpha=0.3)
        
        # Episode lengths
        ax2 = fig.add_subplot(gs[0, 2:])
        ax2.plot(metrics['episode_lengths'], alpha=0.7, color=self.colors['success'])
        if len(metrics['episode_lengths']) > 10:
            window = min(100, len(metrics['episode_lengths']) // 10)
            moving_avg = self._moving_average(metrics['episode_lengths'], window)
            ax2.plot(moving_avg, color=self.colors['warning'], linewidth=2)
        ax2.set_title('Episode Lengths')
        ax2.set_xlabel('Episode')
        ax2.set_ylabel('Steps')
        ax2.grid(True, alpha=0.3)
        
        # Training loss
        ax3 = fig.add_subplot(gs[1, :2])
        if metrics['loss_history']:
            ax3.plot(metrics['loss_history'], alpha=0.7, color=self.colors['warning'])
            if len(metrics['loss_history']) > 100:
                window = min(1000, len(metrics['loss_history']) // 10)
                moving_avg = self._moving_average(metrics['loss_history'], window)
                ax3.plot(moving_avg, color=self.colors['dark'], linewidth=2)
            ax3.set_yscale('log')
        ax3.set_title('Training Loss')
        ax3.set_xlabel('Training Step')
        ax3.set_ylabel('Loss')
        ax3.grid(True, alpha=0.3)
        
        # Q-values
        ax4 = fig.add_subplot(gs[1, 2:])
        if metrics['q_values_history']:
            ax4.plot(metrics['q_values_history'], alpha=0.7, color=self.colors['info'])
            if len(metrics['q_values_history']) > 100:
                window = min(1000, len(metrics['q_values_history']) // 10)
                moving_avg = self._moving_average(metrics['q_values_history'], window)
                ax4.plot(moving_avg, color=self.colors['primary'], linewidth=2)
        ax4.set_title('Average Q-Values')
        ax4.set_xlabel('Training Step')
        ax4.set_ylabel('Q-Value')
        ax4.grid(True, alpha=0.3)
        
        # Reward distribution
        ax5 = fig.add_subplot(gs[2, :2])
        ax5.hist(metrics['episode_rewards'], bins=50, alpha=0.7, 
                color=self.colors['primary'], edgecolor='black')
        ax5.axvline(np.mean(metrics['episode_rewards']), color=self.colors['secondary'], 
                   linestyle='--', linewidth=2)
        ax5.set_title('Reward Distribution')
        ax5.set_xlabel('Episode Reward')
        ax5.set_ylabel('Frequency')
        ax5.grid(True, alpha=0.3)
        
        # Statistics text
        ax6 = fig.add_subplot(gs[2, 2:])
        ax6.axis('off')
        
        stats_text = f"""
        TRAINING STATISTICS
        
        Total Episodes: {len(metrics['episode_rewards'])}
        Total Steps: {metrics.get('step_count', 'N/A')}
        Training Steps: {metrics.get('training_step_count', 'N/A')}
        
        REWARD STATISTICS
        Mean Reward: {np.mean(metrics['episode_rewards']):.2f}
        Std Reward: {np.std(metrics['episode_rewards']):.2f}
        Max Reward: {np.max(metrics['episode_rewards']):.2f}
        Min Reward: {np.min(metrics['episode_rewards']):.2f}
        
        EPISODE STATISTICS
        Mean Length: {np.mean(metrics['episode_lengths']):.1f}
        Std Length: {np.std(metrics['episode_lengths']):.1f}
        
        EXPLORATION
        Current Epsilon: {metrics.get('current_epsilon', 'N/A')}
        
        BUFFER
        Buffer Size: {metrics.get('buffer_size', 'N/A')}
        """
        
        ax6.text(0.1, 0.9, stats_text, transform=ax6.transAxes, fontsize=12,
                verticalalignment='top', bbox=dict(boxstyle="round,pad=0.5", 
                facecolor=self.colors['light'], alpha=0.8))
        
        plt.suptitle('DDQN Training Dashboard', fontsize=20, fontweight='bold')
        
        if save_name:
            plt.savefig(self.save_path / f"{save_name}.png", dpi=self.dpi, bbox_inches='tight')
        
        if show:
            plt.show()
        else:
            plt.close()
    
    def _moving_average(self, data: List[float], window: int) -> List[float]:
        """Calculate moving average of data."""
        if len(data) < window:
            return data
        
        moving_avg = []
        for i in range(len(data)):
            start_idx = max(0, i - window + 1)
            avg = np.mean(data[start_idx:i+1])
            moving_avg.append(avg)
        
        return moving_avg
    
    def save_metrics_summary(self, metrics: Dict[str, Any], filename: str = "metrics_summary.txt"):
        """Save metrics summary to text file."""
        filepath = self.save_path / filename
        
        with open(filepath, 'w') as f:
            f.write("DDQN Training Metrics Summary\n")
            f.write("=" * 50 + "\n\n")
            
            # Basic statistics
            if metrics['episode_rewards']:
                f.write(f"Episodes: {len(metrics['episode_rewards'])}\n")
                f.write(f"Mean Reward: {np.mean(metrics['episode_rewards']):.2f}\n")
                f.write(f"Std Reward: {np.std(metrics['episode_rewards']):.2f}\n")
                f.write(f"Max Reward: {np.max(metrics['episode_rewards']):.2f}\n")
                f.write(f"Min Reward: {np.min(metrics['episode_rewards']):.2f}\n\n")
            
            # Training statistics
            f.write(f"Total Steps: {metrics.get('step_count', 'N/A')}\n")
            f.write(f"Training Steps: {metrics.get('training_step_count', 'N/A')}\n")
            f.write(f"Current Epsilon: {metrics.get('current_epsilon', 'N/A')}\n")
            f.write(f"Buffer Size: {metrics.get('buffer_size', 'N/A')}\n\n")
            
            # Buffer statistics
            if 'buffer_stats' in metrics:
                f.write("Buffer Statistics:\n")
                for key, value in metrics['buffer_stats'].items():
                    f.write(f"  {key}: {value}\n")
        
        print(f"Metrics summary saved to {filepath}")
