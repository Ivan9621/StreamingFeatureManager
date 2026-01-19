# Streaming Features Library

A lightweight, generalizable Python library for tracking features and their derivatives in streaming data applications. Perfect for real-time financial data, online learning, and time-series feature engineering.

## Overview

This library automatically tracks features as they stream in and maintains a comprehensive set of derived values:

- **Current values**: `value`, `abs_value`, `sign_value`
- **Changes**: `value_change`, `abs_value_change`, `sign_value_change`
- **Historical values**: `last_value`, `last_abs_value`, `last_sign_value`
- **Historical changes**: `last_value_change`, `last_abs_value_change`, `last_sign_value_change`

All 12 derived values are automatically computed and maintained for each feature with zero manual bookkeeping.

## Installation

Simply copy `streaming_features.py` to your project directory:

```python
from streaming_features import StreamingFeature, StreamingFeatureManager
```

## Quick Start

### Single Feature

```python
from streaming_features import StreamingFeature

# Create a feature tracker
price = StreamingFeature("price", initial_value=100.0)

# Stream updates
price.update(102.5)
price.update(101.0)

# Access any derivative directly
print(price.value)              # 101.0
print(price.value_change)       # -1.5
print(price.last_value)         # 102.5
print(price.abs_value_change)   # 1.5
print(price.sign_value_change)  # -1.0

# Or get everything as an array
features = price.to_array()  # Shape: (12,)
```

### Multiple Features

```python
from streaming_features import StreamingFeatureManager

# Create manager and add features
manager = StreamingFeatureManager()
manager.add_feature("price", initial_value=100.0)
manager.add_feature("volume", initial_value=1000.0)

# Stream updates
manager.update(price=102.5, volume=1200)
manager.update(price=101.0, volume=900)

# Access features
price = manager['price']
print(price.value_change)  # -1.5

volume = manager['volume']
print(volume.value_change)  # -300

# Get all features as a single array
all_features = manager.to_array()  # Shape: (24,) - 12 per feature
```

## Features

### StreamingFeature Class

A single feature tracker that maintains all derivatives automatically.

#### Attributes

Each `StreamingFeature` maintains 12 attributes:

| Attribute | Description |
|-----------|-------------|
| `value` | Current raw value |
| `abs_value` | Absolute value of current value |
| `sign_value` | Sign of current value (-1, 0, or 1) |
| `value_change` | Change from last value |
| `abs_value_change` | Absolute change from last value |
| `sign_value_change` | Sign of the change |
| `last_value` | Previous raw value |
| `last_abs_value` | Absolute value of previous value |
| `last_sign_value` | Sign of previous value |
| `last_value_change` | Previous change value |
| `last_abs_value_change` | Absolute previous change |
| `last_sign_value_change` | Sign of previous change |

#### Methods

```python
feature = StreamingFeature(name="price", initial_value=100.0)

# Update with new value
feature.update(102.5)

# Get as array (shape: 12)
arr = feature.to_array()

# Get as dictionary
d = feature.to_dict()
```

### StreamingFeatureManager Class

Manages multiple features with unified access.

#### Methods

```python
manager = StreamingFeatureManager()

# Add features
manager.add_feature("price", initial_value=100.0)
manager.add_feature("volume", initial_value=1000.0)

# Update multiple features at once
manager.update(price=102.5, volume=1200)

# Access individual features
price_feature = manager['price']
# or
price_feature = manager.get_feature('price')

# Get all features as concatenated array
all_features = manager.to_array()  # Shape: (n_features * 12,)

# Get specific features in specific order
selected = manager.to_array(feature_names=['volume', 'price'])

# Get as nested dictionary
data = manager.to_dict()
```

## Array Indexing Reference

When you call `.to_array()` on a `StreamingFeature`, you get a numpy array of shape `(12,)` with values in this order:

```python
arr = feature.to_array()

arr[0]  -> value
arr[1]  -> abs_value
arr[2]  -> sign_value
arr[3]  -> value_change
arr[4]  -> abs_value_change
arr[5]  -> sign_value_change
arr[6]  -> last_value
arr[7]  -> last_abs_value
arr[8]  -> last_sign_value
arr[9]  -> last_value_change
arr[10] -> last_abs_value_change
arr[11] -> last_sign_value_change
```

## Use Cases

### 1. Feature Engineering for ML

```python
manager = StreamingFeatureManager()
manager.add_feature("price", 100.0)
manager.add_feature("volume", 1000.0)

feature_vectors = []

for price, volume in data_stream:
    manager.update(price=price, volume=volume)
    features = manager.to_array()
    feature_vectors.append(features)

X = np.vstack(feature_vectors)  # Ready for sklearn/pytorch/etc
```

### 2. Real-time Trading Features

```python
manager = StreamingFeatureManager()
manager.add_feature("price", 100.0)
manager.add_feature("momentum", 0.0)
manager.add_feature("volatility", 1.0)

for tick in market_data:
    manager.update(
        price=tick.close,
        momentum=tick.momentum,
        volatility=tick.vol
    )
    
    # Create interaction features
    p = manager['price']
    m = manager['momentum']
    
    momentum_price_change = m.value * p.value_change
    signed_momentum = m.sign_value * p.abs_value_change
    
    # Use for trading decision...
```

### 3. Custom Derived Features

```python
manager = StreamingFeatureManager()
manager.add_feature("returns", 0.0)
manager.add_feature("volatility", 1.0)

for data in stream:
    manager.update(returns=data.ret, volatility=data.vol)
    
    # Sharpe-like ratio
    sharpe = manager['returns'].value / manager['volatility'].value
    
    # Momentum reversal signal
    reversal = (manager['returns'].sign_value_change == -1)
```

## Design Principles

1. **Zero manual bookkeeping**: All derivatives are automatically maintained
2. **Streaming-first**: Designed for real-time data processing
3. **Flexible access**: Use attributes, arrays, or dictionaries
4. **Generalizable**: Works with any numeric feature
5. **Lightweight**: Pure NumPy, no heavy dependencies
6. **Predictable**: Fixed ordering in arrays for ML pipelines

## Comparison to Manual Tracking

**Before (Manual):**
```python
# In your update loop:
self.last_price = self.price
self.price = new_price
self.price_change = self.price - self.last_price
self.abs_price_change = abs(self.price_change)
self.sign_price_change = np.sign(self.price_change)
self.last_price_change = self.price_change  # Wait, this is wrong...
# ... 10 more lines of bookkeeping ...
```

**After (Streaming Features):**
```python
# One-time setup:
manager.add_feature("price")

# In your update loop:
manager.update(price=new_price)
# All 12 derivatives automatically available!
```

## Advanced Usage

### Combining Base and Derived Features

```python
manager = StreamingFeatureManager()
manager.add_feature("price", 100.0)
manager.add_feature("volume", 1000.0)
manager.add_feature("momentum", 0.0)

for data in stream:
    manager.update(price=data.price, volume=data.volume, momentum=data.momentum)
    
    # Get base features
    base_features = manager.to_array()
    
    # Compute additional derived features
    p = manager['price']
    m = manager['momentum']
    v = manager['volume']
    
    custom_features = np.array([
        m.value * p.value_change,           # momentum-price interaction
        v.abs_value_change / v.value,       # volume change ratio
        p.sign_value_change * m.last_value  # momentum at reversals
    ])
    
    # Combine
    all_features = np.concatenate([base_features, custom_features])
```

### Selective Feature Export

```python
manager = StreamingFeatureManager()
manager.add_feature("price")
manager.add_feature("volume")
manager.add_feature("auxiliary")  # Not needed in final features

# Get only price and volume features
features = manager.to_array(feature_names=['price', 'volume'])
```

## Requirements

- Python 3.7+
- NumPy

## Examples

See `examples.py` for comprehensive examples including:
- Single feature tracking
- Multiple feature management
- ML feature vector construction
- Trading scenario simulation
- Custom derived features

Run examples:
```bash
python examples.py
```

## License

MIT License - feel free to use in your projects!

## Contributing

This is a simple, focused library. If you have suggestions for improvements while maintaining simplicity, please open an issue!

## Author

Created for generalizable feature engineering in streaming data applications.
