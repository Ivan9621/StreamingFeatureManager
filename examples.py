"""
Examples for Streaming Feature Tracker Library

This file demonstrates various use cases of the streaming_features library.
"""

import numpy as np
from streaming_features import StreamingFeature, StreamingFeatureManager


def example_1_single_feature():
    """Example 1: Tracking a single feature (e.g., price)"""
    print("=" * 60)
    print("Example 1: Single Feature Tracking")
    print("=" * 60)
    
    # Create a feature tracker for price
    price = StreamingFeature("price", initial_value=100.0)
    
    # Stream some price updates
    prices = [100.0, 102.5, 101.0, 105.0, 103.5]
    
    print("\nStreaming price updates:")
    for i, p in enumerate(prices):
        price.update(p)
        print(f"\nStep {i+1}: Price = {p}")
        print(f"  value: {price.value}")
        print(f"  abs_value: {price.abs_value}")
        print(f"  sign_value: {price.sign_value}")
        print(f"  value_change: {price.value_change}")
        print(f"  last_value: {price.last_value}")
    
    # Access as array
    print("\nAs array:")
    print(price.to_array())
    
    # Access as dictionary
    print("\nAs dictionary:")
    print(price.to_dict())


def example_2_direct_attribute_access():
    """Example 2: Direct attribute access"""
    print("\n" + "=" * 60)
    print("Example 2: Direct Attribute Access")
    print("=" * 60)
    
    momentum = StreamingFeature("momentum", initial_value=0.0)
    
    # Simulate streaming momentum values
    values = [0.5, -0.3, 0.8, -0.1, 0.2]
    
    print("\nAccessing specific attributes:")
    for val in values:
        momentum.update(val)
        print(f"\nUpdated to {val}")
        print(f"  Current: {momentum.value}")
        print(f"  Change: {momentum.value_change}")
        print(f"  Last change: {momentum.last_value_change}")
        print(f"  Sign of change: {momentum.sign_value_change}")


def example_3_feature_manager():
    """Example 3: Managing multiple features together"""
    print("\n" + "=" * 60)
    print("Example 3: Multiple Features with Manager")
    print("=" * 60)
    
    # Create manager and add features
    manager = StreamingFeatureManager()
    manager.add_feature("price", initial_value=100.0)
    manager.add_feature("volume", initial_value=1000.0)
    manager.add_feature("momentum", initial_value=0.0)
    
    # Stream data
    data = [
        {"price": 100.0, "volume": 1000, "momentum": 0.0},
        {"price": 102.5, "volume": 1200, "momentum": 0.5},
        {"price": 101.0, "volume": 900, "momentum": -0.3},
        {"price": 105.0, "volume": 1500, "momentum": 0.8},
    ]
    
    print("\nStreaming updates:")
    for i, update in enumerate(data):
        manager.update(**update)
        print(f"\nStep {i+1}: {update}")
        
        # Access individual features
        price = manager['price']
        print(f"  Price change: {price.value_change:.2f}")
        print(f"  Volume: {manager['volume'].value:.0f}")
        print(f"  Momentum sign: {manager['momentum'].sign_value:.0f}")
    
    # Get all features as a single array
    print("\nAll features as array:")
    feature_array = manager.to_array()
    print(f"Shape: {feature_array.shape}")
    print(f"Array: {feature_array}")


def example_4_building_feature_vectors():
    """Example 4: Building feature vectors for ML"""
    print("\n" + "=" * 60)
    print("Example 4: Building Feature Vectors for ML")
    print("=" * 60)
    
    manager = StreamingFeatureManager()
    manager.add_feature("close", initial_value=100.0)
    manager.add_feature("volume", initial_value=1000.0)
    
    # Simulate streaming market data
    market_data = [
        (100.0, 1000),
        (101.5, 1200),
        (100.8, 950),
        (103.2, 1400),
        (102.1, 1100),
    ]
    
    feature_vectors = []
    
    print("\nGenerating feature vectors:")
    for close, volume in market_data:
        manager.update(close=close, volume=volume)
        
        # Get feature vector
        features = manager.to_array()
        feature_vectors.append(features)
        
        print(f"\nClose: {close}, Volume: {volume}")
        print(f"  Feature vector shape: {features.shape}")
        print(f"  Close value_change: {manager['close'].value_change:.2f}")
        print(f"  Volume value_change: {manager['volume'].value_change:.0f}")
    
    # Stack all feature vectors
    X = np.vstack(feature_vectors)
    print(f"\nFinal feature matrix shape: {X.shape}")
    print(f"Ready for ML model!")


def example_5_custom_derived_features():
    """Example 5: Creating custom derived features"""
    print("\n" + "=" * 60)
    print("Example 5: Custom Derived Features")
    print("=" * 60)
    
    manager = StreamingFeatureManager()
    manager.add_feature("price", initial_value=100.0)
    manager.add_feature("volume", initial_value=1000.0)
    manager.add_feature("volatility", initial_value=1.0)
    
    prices = [100, 102, 99, 105, 103, 107]
    volumes = [1000, 1200, 800, 1500, 1100, 1300]
    vols = [1.0, 1.2, 1.5, 1.1, 0.9, 1.3]
    
    print("\nCustom features computed from base features:")
    for p, v, vol in zip(prices, volumes, vols):
        manager.update(price=p, volume=v, volatility=vol)
        
        price_feat = manager['price']
        vol_feat = manager['volatility']
        
        # Create custom derived features
        price_change_normalized = price_feat.value_change / vol_feat.value
        momentum_volume_interaction = price_feat.value_change * manager['volume'].value
        
        print(f"\nPrice: {p}, Volume: {v}, Vol: {vol}")
        print(f"  Price change normalized: {price_change_normalized:.4f}")
        print(f"  Momentum-volume interaction: {momentum_volume_interaction:.2f}")
        print(f"  Sign of last price change: {price_feat.last_sign_value_change}")


def example_6_array_indexing_reference():
    """Example 6: Understanding array indexing"""
    print("\n" + "=" * 60)
    print("Example 6: Array Indexing Reference")
    print("=" * 60)
    
    feature = StreamingFeature("example", initial_value=10.0)
    feature.update(15.0)
    feature.update(12.0)
    
    arr = feature.to_array()
    
    print("\nArray indexing guide:")
    print(f"[0] value:                   {arr[0]}")
    print(f"[1] abs_value:               {arr[1]}")
    print(f"[2] sign_value:              {arr[2]}")
    print(f"[3] value_change:            {arr[3]}")
    print(f"[4] abs_value_change:        {arr[4]}")
    print(f"[5] sign_value_change:       {arr[5]}")
    print(f"[6] last_value:              {arr[6]}")
    print(f"[7] last_abs_value:          {arr[7]}")
    print(f"[8] last_sign_value:         {arr[8]}")
    print(f"[9] last_value_change:       {arr[9]}")
    print(f"[10] last_abs_value_change:  {arr[10]}")
    print(f"[11] last_sign_value_change: {arr[11]}")


def example_7_realistic_trading_scenario():
    """Example 7: Realistic trading feature engineering"""
    print("\n" + "=" * 60)
    print("Example 7: Realistic Trading Scenario")
    print("=" * 60)
    
    # Setup features like in the original code
    manager = StreamingFeatureManager()
    manager.add_feature("price", initial_value=100.0)
    manager.add_feature("volume", initial_value=1000.0)
    manager.add_feature("momentum", initial_value=0.0)
    manager.add_feature("volatility", initial_value=1.0)
    
    # Simulate tick data
    print("\nProcessing tick data:")
    ticks = [
        (100.0, 1000, 0.0, 1.0),
        (100.5, 1200, 0.1, 1.1),
        (99.8, 900, -0.2, 1.3),
        (101.2, 1500, 0.3, 1.2),
        (100.9, 1100, 0.05, 1.15),
    ]
    
    for i, (price, volume, momentum, vol) in enumerate(ticks):
        manager.update(price=price, volume=volume, momentum=momentum, volatility=vol)
        
        print(f"\nTick {i+1}:")
        print(f"  Price: {price:.2f} (change: {manager['price'].value_change:.2f})")
        print(f"  Volume: {volume} (change: {manager['volume'].value_change:.0f})")
        
        # Compute interaction features (like in original code)
        p = manager['price']
        m = manager['momentum']
        
        momentum_price_interaction = m.value * p.value_change
        sign_last_momentum_price_change = m.last_sign_value * p.value_change
        
        print(f"  Momentum × Price Change: {momentum_price_interaction:.4f}")
        print(f"  Sign(Last Momentum) × Price Change: {sign_last_momentum_price_change:.4f}")
        
        # Get full feature vector for model
        features = manager.to_array()
        print(f"  Total features: {len(features)}")


if __name__ == "__main__":
    # Run all examples
    example_1_single_feature()
    example_2_direct_attribute_access()
    example_3_feature_manager()
    example_4_building_feature_vectors()
    example_5_custom_derived_features()
    example_6_array_indexing_reference()
    example_7_realistic_trading_scenario()
    
    print("\n" + "=" * 60)
    print("All examples completed!")
    print("=" * 60)
