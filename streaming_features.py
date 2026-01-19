"""
Streaming Feature Tracker Library

A generalized library for tracking features and their derivatives in streaming data.
Each feature automatically maintains:
- Current value, absolute value, and sign
- Changes from last value
- Last values and their derivatives
"""

import numpy as np
from typing import Optional, List, Dict, Any


class StreamingFeature:
    """
    Tracks a single feature and automatically computes derivatives.
    
    Attributes maintained:
        - value: Current raw value
        - abs_value: Absolute value of current value
        - sign_value: Sign of current value (-1, 0, or 1)
        - value_change: Change from last value
        - abs_value_change: Absolute change from last value
        - sign_value_change: Sign of the change
        - last_value: Previous raw value
        - last_abs_value: Absolute value of previous value
        - last_sign_value: Sign of previous value
        - last_value_change: Previous change value
        - last_abs_value_change: Absolute previous change
        - last_sign_value_change: Sign of previous change
    """
    
    def __init__(self, name: str, initial_value: float = 0.0):
        """
        Initialize a streaming feature tracker.
        
        Args:
            name: Name identifier for this feature
            initial_value: Starting value (default: 0.0)
        """
        self.name = name
        
        # Current values
        self.value = initial_value
        self.abs_value = abs(initial_value)
        self.sign_value = np.sign(initial_value)
        
        # Current changes
        self.value_change = 0.0
        self.abs_value_change = 0.0
        self.sign_value_change = 0.0
        
        # Last values
        self.last_value = initial_value
        self.last_abs_value = abs(initial_value)
        self.last_sign_value = np.sign(initial_value)
        
        # Last changes
        self.last_value_change = 0.0
        self.last_abs_value_change = 0.0
        self.last_sign_value_change = 0.0
        
        # Track if this is the first update
        self._first_update = True
    
    def update(self, new_value: float) -> None:
        """
        Update the feature with a new value and compute all derivatives.
        
        Args:
            new_value: The new value to track
        """
        # Store last changes before updating
        self.last_value_change = self.value_change
        self.last_abs_value_change = self.abs_value_change
        self.last_sign_value_change = self.sign_value_change
        
        # Store last values
        self.last_value = self.value
        self.last_abs_value = self.abs_value
        self.last_sign_value = self.sign_value
        
        # Update current value
        self.value = new_value
        self.abs_value = abs(new_value)
        self.sign_value = np.sign(new_value)
        
        # Compute changes
        self.value_change = self.value - self.last_value
        self.abs_value_change = abs(self.value_change)
        self.sign_value_change = np.sign(self.value_change)
        
        # Mark that we've had at least one update
        if self._first_update:
            self._first_update = False
    
    def to_array(self) -> np.ndarray:
        """
        Return all tracked values as a numpy array in a fixed order.
        
        Returns:
            Array of shape (12,) containing all feature derivatives
        """
        return np.array([
            self.value,                    # 0
            self.abs_value,                # 1
            self.sign_value,               # 2
            self.value_change,             # 3
            self.abs_value_change,         # 4
            self.sign_value_change,        # 5
            self.last_value,               # 6
            self.last_abs_value,           # 7
            self.last_sign_value,          # 8
            self.last_value_change,        # 9
            self.last_abs_value_change,    # 10
            self.last_sign_value_change    # 11
        ])
    
    def to_dict(self) -> Dict[str, float]:
        """
        Return all tracked values as a dictionary.
        
        Returns:
            Dictionary with descriptive keys for all values
        """
        return {
            'value': self.value,
            'abs_value': self.abs_value,
            'sign_value': self.sign_value,
            'value_change': self.value_change,
            'abs_value_change': self.abs_value_change,
            'sign_value_change': self.sign_value_change,
            'last_value': self.last_value,
            'last_abs_value': self.last_abs_value,
            'last_sign_value': self.last_sign_value,
            'last_value_change': self.last_value_change,
            'last_abs_value_change': self.last_abs_value_change,
            'last_sign_value_change': self.last_sign_value_change
        }
    
    def __repr__(self) -> str:
        return f"StreamingFeature(name='{self.name}', value={self.value:.4f})"


class StreamingFeatureManager:
    """
    Manages multiple streaming features and provides unified access.
    """
    
    def __init__(self):
        """Initialize an empty feature manager."""
        self.features: Dict[str, StreamingFeature] = {}
        self._feature_order: List[str] = []
    
    def add_feature(self, name: str, initial_value: float = 0.0) -> StreamingFeature:
        """
        Add a new feature to track.
        
        Args:
            name: Unique name for this feature
            initial_value: Starting value (default: 0.0)
            
        Returns:
            The created StreamingFeature object
        """
        if name in self.features:
            raise ValueError(f"Feature '{name}' already exists")
        
        feature = StreamingFeature(name, initial_value)
        self.features[name] = feature
        self._feature_order.append(name)
        return feature
    
    def update(self, **kwargs) -> None:
        """
        Update multiple features at once.
        
        Args:
            **kwargs: Feature names and their new values
            
        Example:
            manager.update(price=100.5, volume=1000)
        """
        for name, value in kwargs.items():
            if name not in self.features:
                raise ValueError(f"Feature '{name}' not found. Add it first using add_feature().")
            self.features[name].update(value)
    
    def get_feature(self, name: str) -> StreamingFeature:
        """
        Get a specific feature object for direct attribute access.
        
        Args:
            name: Name of the feature
            
        Returns:
            The StreamingFeature object
        """
        if name not in self.features:
            raise ValueError(f"Feature '{name}' not found")
        return self.features[name]
    
    def to_array(self, feature_names: Optional[List[str]] = None) -> np.ndarray:
        """
        Get all features as a concatenated numpy array.
        
        Args:
            feature_names: Optional list of specific features to include (in order).
                          If None, uses all features in order of creation.
        
        Returns:
            Concatenated array of all feature derivatives
        """
        if feature_names is None:
            feature_names = self._feature_order
        
        arrays = [self.features[name].to_array() for name in feature_names]
        return np.concatenate(arrays)
    
    def to_dict(self) -> Dict[str, Dict[str, float]]:
        """
        Get all features as a nested dictionary.
        
        Returns:
            Dictionary mapping feature names to their derivative dictionaries
        """
        return {name: feature.to_dict() for name, feature in self.features.items()}
    
    def __getitem__(self, name: str) -> StreamingFeature:
        """Allow dictionary-style access: manager['price']"""
        return self.get_feature(name)
    
    def __repr__(self) -> str:
        return f"StreamingFeatureManager(features={list(self.features.keys())})"
