"""
Simulator for Visual-Inertial SLAM.
Provides a simple simulation environment.
"""

import numpy as np
from .data_generator import DataGenerator


class Simulator:
    """
    Simple simulator for Visual-Inertial SLAM testing.
    """
    
    def __init__(self, camera_matrix, baseline):
        """
        Initialize simulator.
        
        Args:
            camera_matrix: 3x3 camera intrinsic matrix
            baseline: Stereo camera baseline
        """
        self.data_generator = DataGenerator(camera_matrix, baseline)
        self.camera_matrix = camera_matrix
        self.baseline = baseline
    
    def run_simulation(self, duration=30.0, trajectory_type='circle'):
        """
        Run a simulation.
        
        Args:
            duration: Simulation duration in seconds
            trajectory_type: Type of trajectory
            
        Returns:
            dataset: Generated dataset
        """
        return self.data_generator.generate_dataset(
            duration=duration,
            trajectory_type=trajectory_type
        )
