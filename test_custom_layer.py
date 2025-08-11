#!/usr/bin/env python3
"""
Test script to verify the custom DuelingAdvantageNormalization layer works correctly.
"""

import numpy as np
import tensorflow as tf
from ddqn.network import DuelingAdvantageNormalization

def test_custom_layer():
    """Test the custom layer functionality."""
    print("Testing DuelingAdvantageNormalization layer...")
    
    # Create a test input
    test_input = tf.constant([[1.0, 2.0, 3.0, 4.0], [5.0, 6.0, 7.0, 8.0]], dtype=tf.float32)
    print(f"Input shape: {test_input.shape}")
    print(f"Input: {test_input}")
    
    # Create the layer
    layer = DuelingAdvantageNormalization()
    
    # Test the layer
    output = layer(test_input)
    print(f"Output shape: {output.shape}")
    print(f"Output: {output}")
    
    # Expected output should be the mean along axis 1 with keepdims=True
    expected = tf.reduce_mean(test_input, axis=1, keepdims=True)
    print(f"Expected: {expected}")
    
    # Check if they match
    if tf.reduce_all(tf.abs(output - expected) < 1e-6):
        print("✅ Custom layer works correctly!")
        return True
    else:
        print("❌ Custom layer output doesn't match expected!")
        return False

if __name__ == "__main__":
    try:
        test_custom_layer()
    except Exception as e:
        print(f"❌ Test failed: {e}")
        import traceback
        traceback.print_exc()
