"""
Comparison: Original Code vs Streaming Features Library

This file shows how the streaming features library simplifies feature management.
"""

import numpy as np
from streaming_features import StreamingFeatureManager


def original_approach_example():
    """
    Example of manual feature tracking (like in the original code)
    """
    print("=" * 60)
    print("ORIGINAL APPROACH: Manual Tracking")
    print("=" * 60)
    
    # Initialize all tracking variables manually
    price = 100.0
    last_price = 100.0
    price_change = 0.0
    last_price_change = 0.0
    abs_price_change = 0.0
    sign_price_change = 0.0
    
    volume = 1000.0
    last_volume = 1000.0
    volume_change = 0.0
    
    momentum = 0.0
    last_momentum = 0.0
    momentum_change = 0.0
    abs_last_momentum = 0.0
    sign_last_momentum = 0.0
    
    # Simulate streaming updates
    prices = [100, 102, 99, 105, 103]
    volumes = [1000, 1200, 900, 1500, 1100]
    momentums = [0.0, 0.5, -0.3, 0.8, 0.2]
    
    print("\nManual tracking requires updating many variables:")
    
    for p, v, m in zip(prices, volumes, momentums):
        # Update price tracking (7 variables to manage!)
        last_price_change = price_change
        last_price = price
        price = p
        price_change = price - last_price
        abs_price_change = abs(price_change)
        sign_price_change = np.sign(price_change)
        
        # Update volume tracking
        last_volume = volume
        volume = v
        volume_change = volume - last_volume
        
        # Update momentum tracking
        last_momentum = momentum
        momentum = m
        momentum_change = momentum - last_momentum
        abs_last_momentum = abs(last_momentum)
        sign_last_momentum = np.sign(last_momentum)
        
        # Build feature vector manually
        features = np.array([
            price,
            last_price,
            price_change,
            last_price_change,
            abs_price_change,
            sign_price_change,
            volume,
            last_volume,
            volume_change,
            momentum,
            last_momentum,
            momentum_change,
            abs_last_momentum,
            sign_last_momentum,
            # ... many more features
        ])
        
        print(f"Price: {price:.1f}, Features shape: {features.shape}")
    
    print(f"\nTotal lines of tracking code: ~40+ lines")
    print(f"Variables to manage manually: ~15+")
    print(f"Prone to bugs: Yes (easy to forget to update 'last' values)")


def streaming_library_approach():
    """
    Same functionality using the streaming features library
    """
    print("\n" + "=" * 60)
    print("NEW APPROACH: Streaming Features Library")
    print("=" * 60)
    
    # One-time setup
    manager = StreamingFeatureManager()
    manager.add_feature("price", 100.0)
    manager.add_feature("volume", 1000.0)
    manager.add_feature("momentum", 0.0)
    
    # Simulate streaming updates
    prices = [100, 102, 99, 105, 103]
    volumes = [1000, 1200, 900, 1500, 1100]
    momentums = [0.0, 0.5, -0.3, 0.8, 0.2]
    
    print("\nAutomatic tracking with library:")
    
    for p, v, m in zip(prices, volumes, momentums):
        # Single update call
        manager.update(price=p, volume=v, momentum=m)
        
        # All derivatives automatically available
        features = manager.to_array()
        
        print(f"Price: {p:.1f}, Features shape: {features.shape}")
    
    print(f"\nTotal lines of tracking code: ~3 lines")
    print(f"Variables to manage manually: 0")
    print(f"Prone to bugs: No (all tracking is automatic)")
    
    # Easy access to any derivative
    print("\nEasy attribute access:")
    print(f"  Current price: {manager['price'].value}")
    print(f"  Price change: {manager['price'].value_change}")
    print(f"  Last price change: {manager['price'].last_value_change}")
    print(f"  Sign of momentum: {manager['momentum'].sign_value}")


def feature_engineering_comparison():
    """
    Compare creating interaction features
    """
    print("\n" + "=" * 60)
    print("FEATURE ENGINEERING COMPARISON")
    print("=" * 60)
    
    print("\nOriginal approach - creating interaction features:")
    print("""
    # Manual calculation with error-prone variable management
    momentum_price_interaction = momentum * price_change
    sign_last_momentum_price = sign_last_momentum * price_change
    abs_momentum_volume = abs_last_momentum * volume_change
    # ... need to track all these manually
    """)
    
    print("\nStreaming library approach:")
    manager = StreamingFeatureManager()
    manager.add_feature("price", 100.0)
    manager.add_feature("momentum", 0.0)
    manager.add_feature("volume", 1000.0)
    
    manager.update(price=102, momentum=0.5, volume=1200)
    manager.update(price=99, momentum=-0.3, volume=900)
    
    # Clean, readable interaction features
    p = manager['price']
    m = manager['momentum']
    v = manager['volume']
    
    momentum_price_interaction = m.value * p.value_change
    sign_last_momentum_price = m.last_sign_value * p.value_change
    abs_momentum_volume = m.last_abs_value * v.value_change
    
    print(f"""
    # Clean, readable code
    p = manager['price']
    m = manager['momentum']
    v = manager['volume']
    
    momentum_price_interaction = m.value * p.value_change  # {momentum_price_interaction:.2f}
    sign_last_momentum_price = m.last_sign_value * p.value_change  # {sign_last_momentum_price:.2f}
    abs_momentum_volume = m.last_abs_value * v.value_change  # {abs_momentum_volume:.2f}
    """)


def benefits_summary():
    """
    Summarize the benefits
    """
    print("\n" + "=" * 60)
    print("BENEFITS SUMMARY")
    print("=" * 60)
    
    benefits = [
        ("Code Reduction", "~40 lines → ~3 lines", "93% less code"),
        ("Manual Variables", "15+ variables → 0 variables", "100% automated"),
        ("Bug Risk", "High → None", "No manual tracking"),
        ("Readability", "Low → High", "Self-documenting"),
        ("Maintainability", "Poor → Excellent", "Easy to extend"),
        ("Feature Access", "Manual indexing → Named attributes", "Much clearer"),
    ]
    
    print()
    for metric, comparison, improvement in benefits:
        print(f"{metric:20s} | {comparison:30s} | {improvement}")
    
    print("\n" + "=" * 60)


if __name__ == "__main__":
    original_approach_example()
    streaming_library_approach()
    feature_engineering_comparison()
    benefits_summary()
