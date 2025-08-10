# DDQN (Double Deep Q-Network) Reinforcement Learning Framework

A comprehensive implementation of the Double Deep Q-Network algorithm with advanced features and optimizations.

## Features

- **Double Deep Q-Network (DDQN)** with target networks to reduce overestimation bias
- **Dueling Network Architecture** for better value estimation
- **Prioritized Experience Replay** for more efficient learning
- **Soft Target Updates** using Polyak averaging (tau parameter)
- **Multiple Network Architectures**: Dense, CNN, and Hybrid networks
- **Comprehensive Visualization** and analysis tools
- **Command-line Interface** with extensive configuration options
- **Environment Abstraction** supporting OpenAI Gym and custom environments

## Installation

1. Clone the repository:
```bash
git clone <repository_url>
cd RLNew
```

2. Install dependencies:
```bash
uv sync
```

3. Activate the virtual environment:
```bash
source .venv/bin/activate
```

## Quick Start

### Training an Agent

Train on CartPole environment:
```bash
python main.py train --env CartPole-v1 --episodes 1000 --lr 1e-3
```

Train with custom parameters:
```bash
python main.py train --env LunarLander-v2 \
    --episodes 2000 \
    --gamma 0.99 \
    --epsilon-decay 0.995 \
    --tau 0.005 \
    --prioritized-replay \
    --dueling
```

### Testing a Trained Agent

```bash
python main.py test --env CartPole-v1 --model models/cartpole_best --episodes 10 --render
```

### Visualizing Results

```bash
python main.py visualize --results results/training_metrics.json --show
```

### Hyperparameter Sweep

```bash
python main.py sweep --env CartPole-v1 --param learning_rate --values 1e-4,1e-3,1e-2
```

## Architecture

The framework is organized into the following components:

### 1. Algorithm (`ddqn/algorithm.py`)
The main DDQN implementation featuring:
- Double Q-learning to reduce overestimation bias
- Soft target network updates with tau parameter
- Epsilon-greedy exploration with decay
- Experience replay integration
- Comprehensive metrics tracking

### 2. Neural Network (`ddqn/network.py`)
Flexible neural network implementation with:
- Multiple architectures (Dense, CNN, Hybrid)
- Dueling network support
- Batch normalization and dropout
- TensorFlow/Keras backend

### 3. Replay Buffer (`ddqn/replay.py`)
Experience replay with:
- Uniform and prioritized sampling
- Importance sampling for bias correction
- Configurable buffer size and priorities

### 4. Environment Abstraction (`ddqn/environment.py`)
Abstract base class for environments with:
- Unified interface for different environment types
- State/action space management
- Rendering support

### 5. Training Routine (`ddqn/training.py`)
Comprehensive training management:
- Episode loop with evaluation
- Early stopping and checkpointing
- Progress tracking and callbacks
- Model saving and loading

### 6. Visualization (`ddqn/visualization.py`)
Rich visualization suite:
- Training progress plots
- Reward distribution analysis
- Q-value tracking
- Hyperparameter sensitivity analysis
- Comprehensive dashboards

## Configuration

You can use a JSON configuration file instead of command-line arguments:

```bash
python main.py train --env CartPole-v1 --config config_example.json
```

Example configuration file (`config_example.json`):
```json
{
  "training": {
    "episodes": 1000,
    "target_reward": 200.0
  },
  "algorithm": {
    "learning_rate": 0.001,
    "gamma": 0.99,
    "tau": 0.005
  },
  "replay": {
    "buffer_size": 100000,
    "prioritized_replay": true
  }
}
```

## Key Parameters

### Algorithm Parameters
- `--gamma`: Discount factor (default: 0.99)
- `--epsilon-start`: Initial exploration rate (default: 1.0)
- `--epsilon-end`: Final exploration rate (default: 0.01)
- `--epsilon-decay`: Exploration decay rate (default: 0.995)
- `--tau`: Soft update parameter for target network (default: 0.005)

### Network Parameters
- `--network-type`: Architecture type - 'dense', 'cnn', 'hybrid' (default: 'dense')
- `--hidden-layers`: Hidden layer sizes, comma-separated (default: '512,256')
- `--lr`: Learning rate (default: 1e-3)
- `--dueling`: Use dueling architecture (default: True)

### Replay Buffer Parameters
- `--buffer-size`: Experience replay buffer size (default: 100000)
- `--batch-size`: Training batch size (default: 32)
- `--prioritized-replay`: Use prioritized experience replay
- `--train-frequency`: Training frequency in steps (default: 4)
- `--target-update-frequency`: Target network update frequency (default: 100)

## Supported Environments

### OpenAI Gym/Gymnasium Environments
- CartPole-v1
- LunarLander-v2
- Acrobot-v1
- MountainCar-v0
- And many more...

### Custom Environments
- GridWorld: Simple grid navigation task
- SimpleTest: Basic test environment for debugging

## Creating Custom Environments

To create a custom environment, inherit from the `Environment` base class:

```python
from ddqn.environment import Environment
import numpy as np

class MyEnvironment(Environment):
    def __init__(self, name="MyEnv"):
        super().__init__(name)
        # Initialize your environment
    
    def reset(self):
        # Reset to initial state
        return initial_observation
    
    def step(self, action):
        # Execute action and return (observation, reward, done, info)
        return obs, reward, done, info
    
    def render(self, mode='human'):
        # Render the environment
        pass
    
    @property
    def observation_space_shape(self):
        return (observation_dim,)
    
    @property
    def action_space_size(self):
        return num_actions
```

## Advanced Features

### Prioritized Experience Replay
Enable with `--prioritized-replay` for more efficient learning from important experiences.

### Dueling Networks
Enabled by default (`--dueling`), separates value and advantage estimation for better performance.

### Soft Target Updates
Use tau parameter (`--tau`) for gradual target network updates instead of hard copies.

### Multiple Network Types
- **Dense**: Fully connected networks for low-dimensional observations
- **CNN**: Convolutional networks for image-based observations  
- **Hybrid**: Combined architecture for complex observation spaces

### Comprehensive Monitoring
- Real-time training progress
- Episode reward tracking
- Loss and Q-value monitoring
- Buffer utilization statistics
- Automatic visualization generation

## Examples

### Basic Training
```bash
# Train on CartPole with default settings
python main.py train --env CartPole-v1

# Train with custom network architecture
python main.py train --env CartPole-v1 --hidden-layers 256,128,64 --lr 5e-4

# Train with prioritized replay
python main.py train --env LunarLander-v2 --prioritized-replay --episodes 2000
```

### Advanced Training
```bash
# Full configuration with all optimizations
python main.py train --env LunarLander-v2 \
    --episodes 3000 \
    --lr 1e-3 \
    --gamma 0.995 \
    --epsilon-decay 0.998 \
    --tau 0.01 \
    --buffer-size 200000 \
    --batch-size 64 \
    --prioritized-replay \
    --train-frequency 2 \
    --target-update-frequency 50 \
    --hidden-layers 512,512,256 \
    --target-reward 250
```

### Testing and Evaluation
```bash
# Test trained agent
python main.py test --env CartPole-v1 --model results/models/cartpole_best --episodes 20

# Generate visualizations
python main.py visualize --results results/cartpole_results.json --show
```

## Output Structure

Training generates the following outputs:
```
results/
├── models/           # Trained model files
├── plots/           # Generated visualizations
├── logs/            # Training logs
└── results/         # Metrics and results JSON files
```

## Tips for Success

1. **Start Simple**: Begin with basic environments like CartPole before moving to complex ones
2. **Tune Hyperparameters**: Use the sweep functionality to find optimal parameters
3. **Monitor Training**: Watch the plots to ensure stable learning
4. **Use Prioritized Replay**: Often improves sample efficiency
5. **Adjust Network Size**: Larger networks for complex environments
6. **Early Stopping**: Set target rewards to stop when performance is satisfactory

## Troubleshooting

### Common Issues
- **Environment not found**: Ensure the environment name is correct and installed
- **Memory issues**: Reduce buffer size or batch size
- **Slow training**: Increase train frequency or reduce network size
- **Unstable learning**: Try lower learning rates or different tau values

### Performance Tips
- Use GPU acceleration for faster training
- Tune batch size based on available memory
- Adjust training frequency based on environment complexity
- Monitor buffer utilization and adjust size accordingly

## Contributing

Feel free to extend the framework with:
- New environment types
- Additional network architectures
- Alternative algorithms
- Enhanced visualization tools
- Performance optimizations

## License

This project is open source and available under the MIT License.
