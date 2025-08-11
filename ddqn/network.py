"""
Neural Network implementation for DDQN using TensorFlow/Keras.
Supports different network architectures for various environment types.
"""
import tensorflow as tf
from tensorflow import keras
from tensorflow.keras import layers
import numpy as np
from typing import Tuple, List, Optional
import os


class DuelingAdvantageNormalization(layers.Layer):
    """Custom layer for dueling network advantage normalization."""
    
    def __init__(self, **kwargs):
        super(DuelingAdvantageNormalization, self).__init__(**kwargs)
    
    def call(self, inputs):
        return tf.reduce_mean(inputs, axis=1, keepdims=True)
    
    def compute_output_shape(self, input_shape):
        return (input_shape[0], 1)
    
    def get_config(self):
        return super(DuelingAdvantageNormalization, self).get_config()

# Configure GPU settings
def configure_gpu():
    """Configure GPU settings for optimal performance."""
    # Set TensorFlow to use all available CPU cores
    tf.config.threading.set_inter_op_parallelism_threads(0)
    tf.config.threading.set_intra_op_parallelism_threads(0)
    
    # Get list of GPUs
    gpus = tf.config.experimental.list_physical_devices('GPU')
    
    if gpus:
        try:
            # Enable memory growth for all GPUs
            for gpu in gpus:
                tf.config.experimental.set_memory_growth(gpu, True)
            
            # Set up logical devices if needed
            logical_gpus = tf.config.experimental.list_logical_devices('GPU')
            print(f"Physical GPUs: {len(gpus)}, Logical GPUs: {len(logical_gpus)}")
            
            # Disable mixed precision for now to avoid compatibility issues
            # TODO: Re-enable after ensuring compatibility
            # policy = tf.keras.mixed_precision.Policy('mixed_float16')
            # tf.keras.mixed_precision.set_global_policy(policy)
            # print("Mixed precision enabled")
            
        except RuntimeError as e:
            print(f"GPU configuration error: {e}")
    else:
        print("No GPUs found, using CPU with optimized settings")
        # Optimize for CPU performance
        os.environ['TF_CPP_MIN_LOG_LEVEL'] = '2'  # Reduce log verbosity
    
    return len(gpus) > 0

# Configure GPU on import
GPU_AVAILABLE = configure_gpu()


class Network:
    """Neural network for Deep Q-Learning with support for different architectures."""
    
    def __init__(
        self,
        input_shape: Tuple[int, ...],
        output_size: int,
        hidden_layers: List[int] = [512, 256],
        learning_rate: float = 1e-3,
        network_type: str = 'dense',
        dueling: bool = True,
        use_gpu: bool = True
    ):
        """
        Initialize the neural network.
        
        Args:
            input_shape: Shape of input observations
            output_size: Number of possible actions
            hidden_layers: List of hidden layer sizes
            learning_rate: Learning rate for optimizer
            network_type: Type of network ('dense', 'cnn', 'hybrid')
            dueling: Whether to use dueling architecture
            use_gpu: Whether to use GPU if available
        """
        self.input_shape = input_shape
        self.output_size = output_size
        self.hidden_layers = hidden_layers
        self.learning_rate = learning_rate
        self.network_type = network_type
        self.dueling = dueling
        self.use_gpu = use_gpu and GPU_AVAILABLE
        
        # Configure TensorFlow for cleaner execution
        if GPU_AVAILABLE:
            # Suppress TensorFlow warnings
            tf.get_logger().setLevel('ERROR')
            
            # Configure GPU memory growth to prevent warnings
            gpus = tf.config.experimental.list_physical_devices('GPU')
            if gpus:
                for gpu in gpus:
                    tf.config.experimental.set_memory_growth(gpu, True)
        
        # Set device strategy
        if self.use_gpu:
            # Use GPU with strategy for multi-GPU support
            if len(tf.config.experimental.list_physical_devices('GPU')) > 1:
                self.strategy = tf.distribute.MirroredStrategy()
                print(f"Using MirroredStrategy with {self.strategy.num_replicas_in_sync} GPUs")
            else:
                self.strategy = tf.distribute.OneDeviceStrategy("/gpu:0")
                print("Using single GPU strategy")
        else:
            self.strategy = tf.distribute.OneDeviceStrategy("/cpu:0")
            print("Using CPU strategy")
        
        # Build the network within strategy scope
        with self.strategy.scope():
            self.model = self._build_network()
            
            # Compile the model
            optimizer = keras.optimizers.Adam(learning_rate=learning_rate)
            
            # For now, keep it simple without loss scaling to avoid compatibility issues
            # TODO: Re-enable mixed precision optimization after ensuring compatibility
            
            self.model.compile(
                optimizer=optimizer,
                loss='mse',
                metrics=['mae']
            )
        
        # Print model info
        print(f"Network created on {'GPU' if self.use_gpu else 'CPU'}")
        print(f"Model parameters: {self.model.count_params():,}")
        print(f"Network type: {network_type}, Dueling: {dueling}")
    
    def _build_network(self) -> keras.Model:
        """Build the neural network based on the specified type."""
        if self.network_type == 'dense':
            return self._build_dense_network()
        elif self.network_type == 'cnn':
            return self._build_cnn_network()
        elif self.network_type == 'hybrid':
            return self._build_hybrid_network()
        else:
            raise ValueError(f"Unknown network type: {self.network_type}")
    
    def _build_dense_network(self) -> keras.Model:
        """Build a dense (fully connected) network."""
        inputs = keras.Input(shape=self.input_shape)
        
        # Flatten if needed
        if len(self.input_shape) > 1:
            x = layers.Flatten()(inputs)
        else:
            x = inputs
        
        # Hidden layers with dropout and batch normalization
        for units in self.hidden_layers:
            x = layers.Dense(units, activation='relu')(x)
            # x = layers.BatchNormalization()(x)
            # x = layers.Dropout(0.2)(x)
        
        if self.dueling:
            # Dueling architecture
            # Value stream
            value_stream = layers.Dense(256, activation='relu')(x)
            value_stream = layers.Dense(1, name='value')(value_stream)
            
            # Advantage stream
            advantage_stream = layers.Dense(256, activation='relu')(x)
            advantage_stream = layers.Dense(self.output_size, name='advantage')(advantage_stream)
            
            # Combine streams
            # Q(s,a) = V(s) + (A(s,a) - mean(A(s,a)))
            # Use custom layer instead of Lambda for better compatibility
            advantage_mean = DuelingAdvantageNormalization()(advantage_stream)
            outputs = layers.Add()([value_stream, layers.Subtract()([advantage_stream, advantage_mean])])
        else:
            # Standard DQN architecture
            outputs = layers.Dense(self.output_size, name='q_values')(x)
        
        return keras.Model(inputs=inputs, outputs=outputs)
    
    def _build_cnn_network(self) -> keras.Model:
        """Build a convolutional neural network for image inputs."""
        inputs = keras.Input(shape=self.input_shape)
        
        # Convolutional layers
        x = layers.Conv2D(32, (8, 8), strides=4, activation='relu')(inputs)
        x = layers.Conv2D(64, (4, 4), strides=2, activation='relu')(x)
        x = layers.Conv2D(64, (3, 3), strides=1, activation='relu')(x)
        
        # Flatten for dense layers
        x = layers.Flatten()(x)
        
        # Dense layers
        for units in self.hidden_layers:
            x = layers.Dense(units, activation='relu')(x)
            x = layers.Dropout(0.2)(x)
        
        if self.dueling:
            # Dueling architecture for CNN
            value_stream = layers.Dense(256, activation='relu')(x)
            value_stream = layers.Dense(1, name='value')(value_stream)
            
            advantage_stream = layers.Dense(256, activation='relu')(x)
            advantage_stream = layers.Dense(self.output_size, name='advantage')(advantage_stream)
            
            advantage_mean = DuelingAdvantageNormalization()(advantage_stream)
            outputs = layers.Add()([value_stream, layers.Subtract()([advantage_stream, advantage_mean])])
        else:
            outputs = layers.Dense(self.output_size, name='q_values')(x)
        
        return keras.Model(inputs=inputs, outputs=outputs)
    
    def _build_hybrid_network(self) -> keras.Model:
        """Build a hybrid network that can handle both spatial and vector inputs."""
        inputs = keras.Input(shape=self.input_shape)
        
        if len(self.input_shape) == 3:  # Assume image input
            # CNN part
            x = layers.Conv2D(32, (8, 8), strides=4, activation='relu')(inputs)
            x = layers.Conv2D(64, (4, 4), strides=2, activation='relu')(x)
            x = layers.Conv2D(64, (3, 3), strides=1, activation='relu')(x)
            x = layers.Flatten()(x)
        else:
            # Dense part
            x = layers.Flatten()(inputs)
        
        # Common dense layers
        for units in self.hidden_layers:
            x = layers.Dense(units, activation='relu')(x)
            x = layers.BatchNormalization()(x)
            x = layers.Dropout(0.2)(x)
        
        if self.dueling:
            value_stream = layers.Dense(256, activation='relu')(x)
            value_stream = layers.Dense(1, name='value')(value_stream)
            
            advantage_stream = layers.Dense(256, activation='relu')(x)
            advantage_stream = layers.Dense(self.output_size, name='advantage')(advantage_stream)
            
            advantage_mean = DuelingAdvantageNormalization()(advantage_stream)
            outputs = layers.Add()([value_stream, layers.Subtract()([advantage_stream, advantage_mean])])
        else:
            outputs = layers.Dense(self.output_size, name='q_values')(x)
        
        return keras.Model(inputs=inputs, outputs=outputs)
    
    def predict(self, states: np.ndarray) -> np.ndarray:
        """
        Predict Q-values for given states.
        
        Args:
            states: Input states
            
        Returns:
            Predicted Q-values
        """
        # Ensure input is float32 for optimal GPU performance
        if states.dtype != np.float32:
            states = states.astype(np.float32)
        
        with self.strategy.scope():
            # Use direct model call for better compatibility
            predictions = self.model(states, training=False)
            
            # Convert to numpy if needed
            if isinstance(predictions, tf.Tensor):
                predictions = predictions.numpy()
        
        # Convert back to float32 if using mixed precision
        if self.use_gpu and GPU_AVAILABLE:
            predictions = predictions.astype(np.float32)
        
        return predictions
    
    def train_on_batch(self, states: np.ndarray, targets: np.ndarray) -> float:
        """
        Train the network on a batch of data.
        
        Args:
            states: Input states
            targets: Target Q-values
            
        Returns:
            Training loss
        """
        # Ensure inputs are float32
        if states.dtype != np.float32:
            states = states.astype(np.float32)
        if targets.dtype != np.float32:
            targets = targets.astype(np.float32)
        
        # Use a simpler approach that works with all TensorFlow versions
        try:
            # Try using the compiled model's train_on_batch first
            history = self.model.fit(states, targets, batch_size=len(states), 
                                   epochs=1, verbose=0, shuffle=False)
            loss = history.history['loss'][0]
        except Exception:
        
            # Fallback to manual training step
            with self.strategy.scope():
                @tf.function
                def train_step(x, y):
                    with tf.GradientTape() as tape:
                        predictions = self.model(x, training=True)
                        loss = tf.reduce_mean(tf.square(y - predictions))
                    
                    gradients = tape.gradient(loss, self.model.trainable_variables)
                    self.model.optimizer.apply_gradients(zip(gradients, self.model.trainable_variables))
                    return loss
                
                loss = train_step(states, targets)
                
                # Convert to float
                if isinstance(loss, tf.Tensor):
                    loss = float(loss.numpy())
        
        return loss
    
    def get_weights(self) -> List[np.ndarray]:
        """Get network weights."""
        return self.model.get_weights()
    
    def set_weights(self, weights: List[np.ndarray]):
        """Set network weights."""
        self.model.set_weights(weights)
    
    def soft_update(self, other_network: 'Network', tau: float):
        """
        Soft update of network weights using Polyak averaging.
        
        Args:
            other_network: Source network to copy weights from
            tau: Interpolation parameter (0 = no update, 1 = full copy)
        """
        own_weights = self.get_weights()
        other_weights = other_network.get_weights()
        
        updated_weights = []
        for own_w, other_w in zip(own_weights, other_weights):
            updated_weights.append(tau * other_w + (1 - tau) * own_w)
        
        self.set_weights(updated_weights)
    
    def hard_update(self, other_network: 'Network'):
        """
        Hard update (copy) of network weights.
        
        Args:
            other_network: Source network to copy weights from
        """
        self.set_weights(other_network.get_weights())
    
    def save(self, filepath: str):
        """Save the model to file."""
        # Ensure the filepath has the correct extension
        if not filepath.endswith(('.keras', '.h5')):
            filepath = filepath + '.keras'
        
        with self.strategy.scope():
            self.model.save(filepath)
    
    def load(self, filepath: str):
        """Load the model from file with custom object handling."""
        # Ensure the filepath has the correct extension
        if not filepath.endswith(('.keras', '.h5')):
            filepath = filepath + '.keras'
        
        try:
            with self.strategy.scope():
                # Try loading with custom objects for our custom layers
                custom_objects = {
                    'DuelingAdvantageNormalization': DuelingAdvantageNormalization,
                    'tf': tf,  # Make tf available for any Lambda functions
                }
                self.model = keras.models.load_model(filepath, custom_objects=custom_objects)
                print(f"Model loaded successfully from {filepath}")
        except Exception as e:
            # If that fails, try loading without custom objects (for newer models)
            try:
                with self.strategy.scope():
                    self.model = keras.models.load_model(filepath)
                print(f"Model loaded successfully from {filepath} (no custom objects needed)")
            except Exception as e2:
                print(f"Failed to load model from {filepath}")
                print(f"Primary error: {e}")
                print(f"Secondary error: {e2}")
                raise e2
    
    def summary(self):
        """Print model summary."""
        return self.model.summary()
    
    def get_device_info(self) -> dict:
        """Get information about the device being used."""
        info = {
            'using_gpu': self.use_gpu,
            'gpu_available': GPU_AVAILABLE,
            'strategy': type(self.strategy).__name__,
            'mixed_precision': tf.keras.mixed_precision.global_policy().name if GPU_AVAILABLE else 'float32'
        }
        
        if GPU_AVAILABLE:
            gpus = tf.config.experimental.list_physical_devices('GPU')
            info['gpu_count'] = len(gpus)
            info['gpu_names'] = [tf.config.experimental.get_device_details(gpu)['device_name'] for gpu in gpus]
        
        return info
    
    @staticmethod
    def get_gpu_memory_info():
        """Get GPU memory information."""
        if not GPU_AVAILABLE:
            return "No GPU available"
        
        gpu_details = []
        gpus = tf.config.experimental.list_physical_devices('GPU')
        
        for i, gpu in enumerate(gpus):
            try:
                memory_info = tf.config.experimental.get_memory_info(f'GPU:{i}')
                gpu_details.append({
                    'gpu_id': i,
                    'current_memory_mb': memory_info['current'] / (1024**2),
                    'peak_memory_mb': memory_info['peak'] / (1024**2)
                })
            except Exception as e:
                gpu_details.append({
                    'gpu_id': i,
                    'error': str(e)
                })
        
        return gpu_details
