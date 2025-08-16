#!/usr/bin/env python3
"""
Simple demonstration of the Visual-Inertial SLAM system.
"""

import numpy as np
import matplotlib.pyplot as plt
import sys
import os

# Add src to path
sys.path.append(os.path.join(os.path.dirname(__file__), 'src'))

from ekf import EKFSLAM
from simulation.data_generator import DataGenerator
from utils.visualization import plot_trajectory_2d, plot_trajectory_3d


def main():
    """Run a simple demonstration of the SLAM system."""
    print("=== Visual-Inertial SLAM Demonstration ===")
    
    # Camera parameters
    camera_matrix = np.array([
        [525.0, 0, 320.0],
        [0, 525.0, 240.0],
        [0, 0, 1]
    ])
    baseline = 0.12
    
    print(f"Camera matrix:\n{camera_matrix}")
    print(f"Stereo baseline: {baseline} m")
    
    # Initialize data generator
    print("\nGenerating synthetic data...")
    data_generator = DataGenerator(
        camera_matrix=camera_matrix,
        baseline=baseline,
        image_size=(640, 480),
        num_features=50,  # Fewer features for demo
        feature_spread=5.0
    )
    
    # Generate a simple dataset
    dataset = data_generator.generate_dataset(
        duration=10.0,  # Shorter duration
        imu_rate=50.0,  # Lower rate
        camera_rate=5.0,  # Lower rate
        trajectory_type='circle'
    )
    
    print(f"Generated {len(dataset['imu_data'])} IMU measurements")
    print(f"Generated {len(dataset['camera_data'])} camera measurements")
    
    # Initialize EKF-SLAM
    print("\nInitializing EKF-SLAM...")
    ekf_slam = EKFSLAM(
        camera_matrix=camera_matrix,
        baseline=baseline,
        acc_std=0.05,  # Lower noise
        gyro_std=0.005,
        pixel_std=0.5
    )
    
    # Process measurements
    print("\nProcessing measurements...")
    
    # Sort all measurements by timestamp
    all_measurements = []
    
    for timestamp, acc, gyro in dataset['imu_data']:
        all_measurements.append((timestamp, 'imu', (acc, gyro)))
    
    for timestamp, left_img, right_img in dataset['camera_data']:
        all_measurements.append((timestamp, 'camera', (left_img, right_img)))
    
    all_measurements.sort(key=lambda x: x[0])
    
    # Process measurements
    last_imu_time = None
    last_imu_measurement = None
    camera_count = 0
    
    for timestamp, sensor_type, measurement in all_measurements:
        if sensor_type == 'imu':
            last_imu_time = timestamp
            last_imu_measurement = measurement
            
        elif sensor_type == 'camera':
            if last_imu_time is not None and last_imu_measurement is not None:
                dt = timestamp - last_imu_time
                if dt > 0:
                    ekf_slam.predict(last_imu_measurement, dt)
                    last_imu_time = timestamp
            
            left_img, right_img = measurement
            success = ekf_slam.update(left_img, right_img)
            
            if success:
                camera_count += 1
    
    print(f"Processing completed!")
    print(f"Successful camera updates: {camera_count}/{len(dataset['camera_data'])}")
    
    # Get results
    trajectory = ekf_slam.get_trajectory()
    feature_history = ekf_slam.get_feature_history()
    
    print(f"\nEstimated trajectory length: {len(trajectory)} poses")
    print(f"Feature tracking history: {len(feature_history)} updates")
    
    # Get ground truth
    ground_truth = dataset['ground_truth']
    gt_positions = ground_truth['positions']
    gt_quaternions = ground_truth['quaternions']
    
    # Compute errors
    if len(trajectory) > 0:
        position_error = ekf_slam.compute_position_error(gt_positions)
        orientation_error = ekf_slam.compute_orientation_error(gt_quaternions)
        
        print(f"RMS Position Error: {position_error:.3f} m")
        print(f"RMS Orientation Error: {orientation_error:.3f} degrees")
    
    # Create simple visualizations
    print("\nCreating visualizations...")
    
    if len(trajectory) > 0:
        # 2D trajectory
        plot_trajectory_2d(
            trajectory,
            ground_truth=gt_positions,
            title="SLAM Trajectory (Top View)",
            save_path="data/demo_trajectory_2d.png",
            show=False
        )
        
        # 3D trajectory
        plot_trajectory_3d(
            trajectory,
            ground_truth=gt_positions,
            title="SLAM Trajectory (3D)",
            save_path="data/demo_trajectory_3d.png",
            show=False
        )
        
        print("Visualizations saved to data/ directory")
        
        # Show final trajectory
        print("\nDisplaying final trajectory...")
        plot_trajectory_2d(
            trajectory,
            ground_truth=gt_positions,
            title="Final SLAM Trajectory",
            show=True
        )
    
    # Print system information
    print("\n=== System Information ===")
    print("State vector dimension: 16")
    print("State components:")
    print("  - Position (3D): x, y, z")
    print("  - Orientation (quaternion): w, x, y, z")
    print("  - Velocity (3D): vx, vy, vz")
    print("  - Accelerometer bias (3D): bax, bay, baz")
    print("  - Gyroscope bias (3D): bgx, bgy, bgz")
    
    print("\nSensor fusion:")
    print("  - IMU: Accelerometer + Gyroscope")
    print("  - Camera: Stereo vision")
    print("  - Feature detection: ORB")
    print("  - Filter: Extended Kalman Filter")
    
    print("\nKey features:")
    print("  - SE(3) kinematics")
    print("  - Quaternion integration")
    print("  - Feature tracking")
    print("  - Stereo triangulation")
    print("  - Real-time processing")
    
    print("\nDemonstration completed successfully!")


if __name__ == "__main__":
    # Create data directory if it doesn't exist
    os.makedirs('data', exist_ok=True)
    
    # Run demonstration
    main()
