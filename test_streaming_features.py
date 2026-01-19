"""
Tests for Streaming Features Library
"""

import numpy as np
from streaming_features import StreamingFeature, StreamingFeatureManager


def test_single_feature_basic():
    """Test basic single feature functionality"""
    print("Testing single feature basic functionality...")
    
    feature = StreamingFeature("test", initial_value=10.0)
    
    # Initial state
    assert feature.value == 10.0
    assert feature.last_value == 10.0
    assert feature.value_change == 0.0
    
    # First update
    feature.update(15.0)
    assert feature.value == 15.0
    assert feature.last_value == 10.0
    assert feature.value_change == 5.0
    assert feature.abs_value_change == 5.0
    assert feature.sign_value_change == 1.0
    
    # Second update
    feature.update(12.0)
    assert feature.value == 12.0
    assert feature.last_value == 15.0
    assert feature.value_change == -3.0
    assert feature.abs_value_change == 3.0
    assert feature.sign_value_change == -1.0
    assert feature.last_value_change == 5.0
    assert feature.last_abs_value_change == 5.0
    
    print("✓ Single feature basic test passed")


def test_negative_values():
    """Test handling of negative values"""
    print("Testing negative value handling...")
    
    feature = StreamingFeature("test", initial_value=5.0)
    
    feature.update(-3.0)
    assert feature.value == -3.0
    assert feature.abs_value == 3.0
    assert feature.sign_value == -1.0
    assert feature.value_change == -8.0
    
    feature.update(-7.0)
    assert feature.value == -7.0
    assert feature.abs_value == 7.0
    assert feature.sign_value == -1.0
    assert feature.value_change == -4.0
    assert feature.last_value == -3.0
    assert feature.last_abs_value == 3.0
    assert feature.last_sign_value == -1.0
    
    print("✓ Negative value test passed")


def test_zero_values():
    """Test handling of zero values"""
    print("Testing zero value handling...")
    
    feature = StreamingFeature("test", initial_value=5.0)
    
    feature.update(0.0)
    assert feature.value == 0.0
    assert feature.abs_value == 0.0
    assert feature.sign_value == 0.0
    assert feature.value_change == -5.0
    
    print("✓ Zero value test passed")


def test_array_output():
    """Test array output format"""
    print("Testing array output...")
    
    feature = StreamingFeature("test", initial_value=10.0)
    feature.update(15.0)
    feature.update(12.0)
    
    arr = feature.to_array()
    
    assert arr.shape == (12,)
    assert arr[0] == feature.value
    assert arr[1] == feature.abs_value
    assert arr[2] == feature.sign_value
    assert arr[3] == feature.value_change
    assert arr[4] == feature.abs_value_change
    assert arr[5] == feature.sign_value_change
    assert arr[6] == feature.last_value
    assert arr[7] == feature.last_abs_value
    assert arr[8] == feature.last_sign_value
    assert arr[9] == feature.last_value_change
    assert arr[10] == feature.last_abs_value_change
    assert arr[11] == feature.last_sign_value_change
    
    print("✓ Array output test passed")


def test_dict_output():
    """Test dictionary output"""
    print("Testing dictionary output...")
    
    feature = StreamingFeature("test", initial_value=10.0)
    feature.update(15.0)
    
    d = feature.to_dict()
    
    assert d['value'] == 15.0
    assert d['last_value'] == 10.0
    assert d['value_change'] == 5.0
    assert d['abs_value_change'] == 5.0
    assert d['sign_value_change'] == 1.0
    
    print("✓ Dictionary output test passed")


def test_feature_manager():
    """Test feature manager functionality"""
    print("Testing feature manager...")
    
    manager = StreamingFeatureManager()
    manager.add_feature("price", 100.0)
    manager.add_feature("volume", 1000.0)
    
    # Test update
    manager.update(price=105.0, volume=1200.0)
    
    assert manager['price'].value == 105.0
    assert manager['price'].value_change == 5.0
    assert manager['volume'].value == 1200.0
    assert manager['volume'].value_change == 200.0
    
    # Test array output
    arr = manager.to_array()
    assert arr.shape == (24,)  # 2 features × 12 values each
    
    # Test selective array output
    arr_price = manager.to_array(['price'])
    assert arr_price.shape == (12,)
    
    print("✓ Feature manager test passed")


def test_streaming_sequence():
    """Test a realistic streaming sequence"""
    print("Testing streaming sequence...")
    
    manager = StreamingFeatureManager()
    manager.add_feature("price", 100.0)
    
    prices = [100, 102, 99, 105, 103]
    
    for i, p in enumerate(prices):
        manager.update(price=p)
        
        if i > 0:
            expected_change = prices[i] - prices[i-1]
            assert manager['price'].value_change == expected_change
        
        if i > 1:
            expected_last_change = prices[i-1] - prices[i-2]
            assert manager['price'].last_value_change == expected_last_change
    
    print("✓ Streaming sequence test passed")


def test_interaction_features():
    """Test creating interaction features like in original code"""
    print("Testing interaction features...")
    
    manager = StreamingFeatureManager()
    manager.add_feature("momentum", 0.0)
    manager.add_feature("price_change", 0.0)
    
    manager.update(momentum=0.5, price_change=2.0)
    manager.update(momentum=0.3, price_change=-1.0)
    
    # Create interaction like: momentum * price_change
    interaction = manager['momentum'].value * manager['price_change'].value
    assert interaction == 0.3 * -1.0
    
    # Create interaction like: sign(last_momentum) * price_change
    interaction2 = manager['momentum'].last_sign_value * manager['price_change'].value
    assert interaction2 == 1.0 * -1.0
    
    print("✓ Interaction features test passed")


def test_sign_function():
    """Test sign value calculations"""
    print("Testing sign calculations...")
    
    feature = StreamingFeature("test", initial_value=0.0)
    
    # Positive value
    feature.update(5.0)
    assert feature.sign_value == 1.0
    
    # Negative value
    feature.update(-3.0)
    assert feature.sign_value == -1.0
    
    # Zero value
    feature.update(0.0)
    assert feature.sign_value == 0.0
    
    print("✓ Sign calculation test passed")


def run_all_tests():
    """Run all tests"""
    print("=" * 60)
    print("Running Streaming Features Library Tests")
    print("=" * 60)
    print()
    
    test_single_feature_basic()
    test_negative_values()
    test_zero_values()
    test_array_output()
    test_dict_output()
    test_feature_manager()
    test_streaming_sequence()
    test_interaction_features()
    test_sign_function()
    
    print()
    print("=" * 60)
    print("All tests passed! ✓")
    print("=" * 60)


if __name__ == "__main__":
    run_all_tests()
