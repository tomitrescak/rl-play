#!/usr/bin/env python3
"""
GPU Test Script for DDQN Implementation
Tests GPU detection, memory allocation, and basic operations.
"""

import tensorflow as tf
import numpy as np
from ddqn.network import Network, configure_gpu, GPU_AVAILABLE

def test_gpu_detection():
    """Test GPU detection and configuration."""
    print("="*60)
    print("GPU DETECTION TEST")
    print("="*60)
    
    # Check TensorFlow GPU support
    print(f"TensorFlow version: {tf.__version__}")
    print(f"TensorFlow built with CUDA: {tf.test.is_built_with_cuda()}")
    print(f"GPU Available: {GPU_AVAILABLE}")
    
    # List physical devices
    gpus = tf.config.experimental.list_physical_devices('GPU')
    cpus = tf.config.experimental.list_physical_devices('CPU')
    
    print(f"\nPhysical Devices:")
    print(f"  CPUs: {len(cpus)}")
    print(f"  GPUs: {len(gpus)}")
    
    if gpus:
        for i, gpu in enumerate(gpus):
            details = tf.config.experimental.get_device_details(gpu)
            print(f"  GPU {i}: {details.get('device_name', 'Unknown')}")
    
    # Test GPU operations
    if GPU_AVAILABLE:
        print(f"\nTesting GPU operations...")
        try:
            with tf.device('/GPU:0'):
                # Simple matrix operation
                a = tf.constant([[1.0, 2.0], [3.0, 4.0]])
                b = tf.constant([[5.0, 6.0], [7.0, 8.0]])
                c = tf.matmul(a, b)
                print(f"  GPU matrix multiplication successful: {c.numpy()}")
        except Exception as e:
            print(f"  GPU operation failed: {e}")
    
    return GPU_AVAILABLE

def test_network_creation():
    """Test network creation with GPU support."""
    print("\n" + "="*60)
    print("NETWORK CREATION TEST")
    print("="*60)
    
    # Test parameters
    input_shape = (4,)  # CartPole observation space
    output_size = 2     # CartPole action space
    
    try:
        # Create network with GPU
        print("Creating network with GPU support...")
        network_gpu = Network(
            input_shape=input_shape,
            output_size=output_size,
            hidden_layers=[128, 64],
            use_gpu=True
        )
        
        device_info = network_gpu.get_device_info()
        print(f"Network device info: {device_info}")
        
        # Test prediction
        test_input = np.random.random((32, 4)).astype(np.float32)
        predictions = network_gpu.predict(test_input)
        print(f"Prediction shape: {predictions.shape}")
        print(f"Prediction successful: {predictions is not None}")
        
        # Test training
        targets = np.random.random((32, 2)).astype(np.float32)
        loss = network_gpu.train_on_batch(test_input, targets)
        print(f"Training loss: {loss}")
        
        return True
        
    except Exception as e:
        print(f"Network creation failed: {e}")
        return False

def benchmark_performance():
    """Benchmark GPU vs CPU performance."""
    print("\n" + "="*60)
    print("PERFORMANCE BENCHMARK")
    print("="*60)
    
    input_shape = (84, 84, 4)  # Atari-like input
    output_size = 4
    batch_size = 64
    
    # Create test data
    test_data = np.random.random((batch_size, 84, 84, 4)).astype(np.float32)
    test_targets = np.random.random((batch_size, output_size)).astype(np.float32)
    
    # Test GPU performance
    if GPU_AVAILABLE:
        print("Testing GPU performance...")
        try:
            network_gpu = Network(
                input_shape=input_shape,
                output_size=output_size,
                network_type='cnn',
                hidden_layers=[256, 128],
                use_gpu=True
            )
            
            import time
            
            # Warm up
            for _ in range(5):
                _ = network_gpu.predict(test_data)
            
            # Benchmark prediction
            start_time = time.time()
            for _ in range(50):
                _ = network_gpu.predict(test_data)
            gpu_pred_time = time.time() - start_time
            
            # Benchmark training
            start_time = time.time()
            for _ in range(50):
                _ = network_gpu.train_on_batch(test_data, test_targets)
            gpu_train_time = time.time() - start_time
            
            print(f"GPU Prediction time (50 batches): {gpu_pred_time:.3f}s")
            print(f"GPU Training time (50 batches): {gpu_train_time:.3f}s")
            
        except Exception as e:
            print(f"GPU benchmark failed: {e}")
    
    # Test CPU performance
    print("Testing CPU performance...")
    try:
        network_cpu = Network(
            input_shape=input_shape,
            output_size=output_size,
            network_type='cnn',
            hidden_layers=[256, 128],
            use_gpu=False
        )
        
        import time
        
        # Warm up
        for _ in range(5):
            _ = network_cpu.predict(test_data)
        
        # Benchmark prediction
        start_time = time.time()
        for _ in range(50):
            _ = network_cpu.predict(test_data)
        cpu_pred_time = time.time() - start_time
        
        # Benchmark training
        start_time = time.time()
        for _ in range(50):
            _ = network_cpu.train_on_batch(test_data, test_targets)
        cpu_train_time = time.time() - start_time
        
        print(f"CPU Prediction time (50 batches): {cpu_pred_time:.3f}s")
        print(f"CPU Training time (50 batches): {cpu_train_time:.3f}s")
        
        if GPU_AVAILABLE:
            print(f"\nSpeedup:")
            print(f"  Prediction: {cpu_pred_time/gpu_pred_time:.2f}x")
            print(f"  Training: {cpu_train_time/gpu_train_time:.2f}x")
        
    except Exception as e:
        print(f"CPU benchmark failed: {e}")

def main():
    """Run all GPU tests."""
    print("DDQN GPU Test Suite")
    print("This script tests GPU detection, network creation, and performance")
    
    # Run tests
    gpu_available = test_gpu_detection()
    network_created = test_network_creation()
    
    if gpu_available and network_created:
        benchmark_performance()
    
    print("\n" + "="*60)
    print("TEST SUMMARY")
    print("="*60)
    print(f"GPU Available: {gpu_available}")
    print(f"Network Creation: {'Success' if network_created else 'Failed'}")
    
    if gpu_available:
        print("\nRecommendations:")
        print("- GPU acceleration is available and working")
        print("- Use --no-gpu flag to disable GPU if needed")
        print("- Consider using larger batch sizes for better GPU utilization")
    else:
        print("\nRecommendations:")
        print("- Install CUDA and cuDNN for GPU acceleration")
        print("- Verify TensorFlow-GPU installation")
        print("- Training will use CPU (slower but functional)")

if __name__ == "__main__":
    main()
