"""
Main simulation example for Visual-Inertial SLAM.
Demonstrates the complete EKF-SLAM system with synthetic data.
"""

import numpy as np
import matplotlib.pyplot as plt
import time
from tqdm import tqdm

# Add src to path
import sys
import os
sys.path.append(os.path.join(os.path.dirname(__file__), '..', 'src'))

from ekf import EKFSLAM
from simulation import DataGenerator
from utils.visualization import *


def main():
    """Run the main SLAM simulation."""
    print("=== Visual-Inertial SLAM Simulation ===")
    
    # Camera parameters
    fx = 525.0  # focal length x
    fy = 525.0  # focal length y
    cx = 320.0  # principal point x
    cy = 240.0  # principal point y
    baseline = 0.12  # stereo baseline in meters
    
    camera_matrix = np.array([
        [fx, 0, cx],
        [0, fy, cy],
        [0, 0, 1]
    ])
    
    print(f"Camera matrix:\n{camera_matrix}")
    print(f"Stereo baseline: {baseline} m")
    
    # Initialize data generator
    print("\nGenerating synthetic data...")
    data_generator = DataGenerator(
        camera_matrix=camera_matrix,
        baseline=baseline,
        image_size=(640, 480),
        num_features=200,
        feature_spread=15.0
    )
    
    # Generate dataset
    dataset = data_generator.generate_dataset(
        duration=30.0,  # 30 seconds
        imu_rate=100.0,  # 100 Hz IMU
        camera_rate=10.0,  # 10 Hz camera
        trajectory_type='circle'  # circular trajectory
    )
    
    print(f"Generated {len(dataset['imu_data'])} IMU measurements")
    print(f"Generated {len(dataset['camera_data'])} camera measurements")
    
    # Initialize EKF-SLAM
    print("\nInitializing EKF-SLAM...")
    ekf_slam = EKFSLAM(
        camera_matrix=camera_matrix,
        baseline=baseline,
        initial_pose=(np.array([0, 0, 0]), np.array([1, 0, 0, 0])),
        initial_velocity=np.array([0, 0, 0]),
        initial_bias=(np.array([0, 0, 0]), np.array([0, 0, 0])),
        acc_std=0.1,
        gyro_std=0.01,
        acc_bias_std=0.001,
        gyro_bias_std=0.001,
        pixel_std=1.0,
        feature_detector='ORB'
    )
    
    # Process measurements
    print("\nProcessing measurements...")
    start_time = time.time()
    
    # Sort all measurements by timestamp
    all_measurements = []
    
    for timestamp, acc, gyro in dataset['imu_data']:
        all_measurements.append((timestamp, 'imu', (acc, gyro)))
    
    for timestamp, left_img, right_img in dataset['camera_data']:
        all_measurements.append((timestamp, 'camera', (left_img, right_img)))
    
    all_measurements.sort(key=lambda x: x[0])
    
    # Process measurements with progress bar
    last_imu_time = None
    last_imu_measurement = None
    camera_count = 0
    
    for timestamp, sensor_type, measurement in tqdm(all_measurements, desc="Processing"):
        if sensor_type == 'imu':
            # Store IMU measurement for prediction
            last_imu_time = timestamp
            last_imu_measurement = measurement
            
        elif sensor_type == 'camera':
            # Predict using IMU if available
            if last_imu_time is not None and last_imu_measurement is not None:
                dt = timestamp - last_imu_time
                if dt > 0:
                    ekf_slam.predict(last_imu_measurement, dt)
                    last_imu_time = timestamp
            
            # Update using camera
            left_img, right_img = measurement
            success = ekf_slam.update(left_img, right_img)
            
            if success:
                camera_count += 1
    
    processing_time = time.time() - start_time
    print(f"\nProcessing completed in {processing_time:.2f} seconds")
    print(f"Successful camera updates: {camera_count}/{len(dataset['camera_data'])}")
    
    # Get results
    trajectory = ekf_slam.get_trajectory()
    feature_history = ekf_slam.get_feature_history()
    
    print(f"\nEstimated trajectory length: {len(trajectory)} poses")
    print(f"Feature tracking history: {len(feature_history)} updates")
    
    # Compute errors if ground truth available
    if 'ground_truth' in dataset:
        ground_truth = dataset['ground_truth']
        gt_positions = ground_truth['positions']
        gt_quaternions = ground_truth['quaternions']
        
        # Compute position error
        position_error = ekf_slam.compute_position_error(gt_positions)
        print(f"RMS Position Error: {position_error:.3f} m")
        
        # Compute orientation error
        orientation_error = ekf_slam.compute_orientation_error(gt_quaternions)
        print(f"RMS Orientation Error: {orientation_error:.3f} degrees")
    
    # Create visualizations
    print("\nCreating visualizations...")
    
    # 3D trajectory
    plot_trajectory_3d(
        trajectory, 
        ground_truth=gt_positions if 'ground_truth' in dataset else None,
        title="Visual-Inertial SLAM Trajectory",
        save_path="data/trajectory_3d.png",
        show=False
    )
    
    # 2D trajectory
    plot_trajectory_2d(
        trajectory,
        ground_truth=gt_positions if 'ground_truth' in dataset else None,
        title="SLAM Trajectory (Top View)",
        save_path="data/trajectory_2d.png",
        show=False
    )
    
    # Orientation
    plot_orientation_euler(
        trajectory,
        title="Orientation (Euler Angles)",
        save_path="data/orientation.png",
        show=False
    )
    
    # Feature tracking
    if feature_history:
        plot_feature_tracking(
            feature_history,
            title="Feature Tracking Statistics",
            save_path="data/feature_tracking.png",
            show=False
        )
    
    # Error comparison
    if 'ground_truth' in dataset:
        plot_error_comparison(
            trajectory, gt_positions, 
            [pose[1] for pose in trajectory], gt_quaternions,
            title="Error Analysis",
            save_path="data/error_analysis.png",
            show=False
        )
    
    # Summary plot
    create_summary_plot(
        ekf_slam,
        ground_truth_trajectory=gt_positions if 'ground_truth' in dataset else None,
        ground_truth_orientations=gt_quaternions if 'ground_truth' in dataset else None,
        save_path="data/summary.png",
        show=False
    )
    
    print("Visualizations saved to data/ directory")
    
    # Save results
    print("\nSaving results...")
    results = {
        'trajectory': trajectory,
        'feature_history': feature_history,
        'processing_time': processing_time,
        'camera_updates': camera_count,
        'total_camera_measurements': len(dataset['camera_data'])
    }
    
    if 'ground_truth' in dataset:
        results['position_error'] = position_error
        results['orientation_error'] = orientation_error
    
    import pickle
    with open('data/slam_results.pkl', 'wb') as f:
        pickle.dump(results, f)
    
    print("Results saved to data/slam_results.pkl")
    
    # Print final statistics
    print("\n=== Final Statistics ===")
    print(f"Total processing time: {processing_time:.2f} s")
    print(f"Average processing time per measurement: {processing_time/len(all_measurements)*1000:.2f} ms")
    print(f"Camera update success rate: {camera_count/len(dataset['camera_data'])*100:.1f}%")
    
    if 'ground_truth' in dataset:
        print(f"Final position error: {position_error:.3f} m")
        print(f"Final orientation error: {orientation_error:.3f} degrees")
    
    # Show final trajectory
    print("\nDisplaying final trajectory...")
    create_summary_plot(
        ekf_slam,
        ground_truth_trajectory=gt_positions if 'ground_truth' in dataset else None,
        ground_truth_orientations=gt_quaternions if 'ground_truth' in dataset else None,
        show=True
    )
    
    print("\nSimulation completed successfully!")


if __name__ == "__main__":
    # Create data directory if it doesn't exist
    os.makedirs('data', exist_ok=True)
    
    # Run simulation
    main()
