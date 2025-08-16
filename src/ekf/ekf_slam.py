"""
Extended Kalman Filter for Visual-Inertial SLAM.
Main implementation combining IMU prediction and stereo camera updates.
"""

import numpy as np
import sys
import os
sys.path.append(os.path.join(os.path.dirname(__file__), '..'))
from ekf.state_model import StateModel
from ekf.measurement_model import MeasurementModel
from utils.geometry import *


class EKFSLAM:
    """
    Extended Kalman Filter for Visual-Inertial SLAM.
    
    Combines IMU measurements for prediction and stereo camera observations
    for updates to perform simultaneous localization and mapping.
    """
    
    def __init__(self, camera_matrix, baseline, initial_pose=None, 
                 initial_velocity=None, initial_bias=None,
                 acc_std=0.1, gyro_std=0.01, acc_bias_std=0.001, gyro_bias_std=0.001,
                 pixel_std=1.0, feature_detector='ORB'):
        """
        Initialize EKF-SLAM.
        
        Args:
            camera_matrix: 3x3 camera intrinsic matrix
            baseline: Stereo camera baseline
            initial_pose: Initial pose (position, quaternion)
            initial_velocity: Initial velocity
            initial_bias: Initial IMU biases (acc_bias, gyro_bias)
            acc_std: Accelerometer noise standard deviation
            gyro_std: Gyroscope noise standard deviation
            acc_bias_std: Accelerometer bias random walk standard deviation
            gyro_bias_std: Gyroscope bias random walk standard deviation
            pixel_std: Pixel noise standard deviation
            feature_detector: Feature detector type
        """
        # Initialize state model
        self.state_model = StateModel()
        
        # Initialize measurement model
        self.measurement_model = MeasurementModel(camera_matrix, baseline, feature_detector)
        
        # Noise parameters
        self.acc_std = acc_std
        self.gyro_std = gyro_std
        self.acc_bias_std = acc_bias_std
        self.gyro_bias_std = gyro_bias_std
        self.pixel_std = pixel_std
        
        # Initialize state
        if initial_pose is None:
            initial_pose = (np.zeros(3), np.array([1, 0, 0, 0]))  # Identity pose
        
        if initial_velocity is None:
            initial_velocity = np.zeros(3)
        
        if initial_bias is None:
            initial_bias = (np.zeros(3), np.zeros(3))  # No bias
        
        acc_bias, gyro_bias = initial_bias
        self.state = self.state_model.get_state_vector(initial_pose, initial_velocity, 
                                                      acc_bias, gyro_bias).astype(np.float64)
        
        # Initialize covariance matrix
        self.P = np.eye(16) * 0.1  # Initial uncertainty
        
        # History for visualization
        self.trajectory = []
        self.covariance_history = []
        self.feature_history = []
        
        # Timing
        self.last_imu_time = None
        self.last_camera_time = None
        
    def predict(self, imu_measurement, dt):
        """
        Prediction step using IMU measurements.
        
        Args:
            imu_measurement: (accelerometer, gyroscope) tuple
            dt: Time step
        """
        # Predict state
        self.state = self.state_model.predict_state(self.state, imu_measurement, dt)
        
        # Compute Jacobian
        F = self.state_model.compute_jacobian_F(self.state, imu_measurement, dt)
        
        # Compute process noise
        Q = self.state_model.compute_process_noise_Q(dt, self.acc_std, self.gyro_std,
                                                   self.acc_bias_std, self.gyro_bias_std)
        
        # Update covariance
        self.P = F @ self.P @ F.T + Q
        
        # Store trajectory
        pose = self.state_model.get_pose_from_state(self.state)
        self.trajectory.append(pose)
        self.covariance_history.append(self.P.copy())
        
    def update(self, left_image, right_image):
        """
        Update step using stereo camera observations.
        
        Args:
            left_image: Left camera image
            right_image: Right camera image
            
        Returns:
            success: Whether update was successful
        """
        # Track features
        tracking_result = self.measurement_model.track_features(left_image, right_image)
        
        if not tracking_result['success'] or len(tracking_result['tracked_3d']) < 5:
            return False
        
        # Extract tracked features
        points_3d = tracking_result['tracked_3d']
        measurements = tracking_result['tracked_2d']
        
        # Predict measurements
        predicted_measurements = self.measurement_model.predict_measurements(self.state, points_3d)
        
        # Compute innovation
        innovation = measurements.flatten() - predicted_measurements.flatten()
        
        # Compute measurement Jacobian
        H = self.measurement_model.compute_measurement_jacobian(self.state, points_3d)
        
        # Compute measurement noise
        R = self.measurement_model.compute_measurement_noise_R(len(points_3d), self.pixel_std)
        
        # Compute Kalman gain
        S = H @ self.P @ H.T + R
        K = self.P @ H.T @ np.linalg.inv(S)
        
        # Update state
        state_update = K @ innovation
        self.state += state_update
        
        # Normalize quaternion
        q = self.state[3:7]
        self.state[3:7] = normalize_quaternion(q)
        
        # Update covariance
        I = np.eye(16)
        self.P = (I - K @ H) @ self.P
        
        # Store trajectory (also update during measurement updates)
        pose = self.state_model.get_pose_from_state(self.state)
        if len(self.trajectory) == 0 or not np.array_equal(self.trajectory[-1][0], pose[0]):
            self.trajectory.append(pose)
        
        # Store features
        self.feature_history.append({
            'points_3d': points_3d,
            'measurements': measurements,
            'reprojection_error': self.measurement_model.compute_reprojection_error(
                self.state, points_3d, measurements)
        })
        
        return True
    
    def process_measurements(self, imu_data, camera_data):
        """
        Process synchronized IMU and camera measurements.
        
        Args:
            imu_data: List of (timestamp, acc, gyro) tuples
            camera_data: List of (timestamp, left_image, right_image) tuples
        """
        # Sort measurements by timestamp
        all_measurements = []
        
        for timestamp, acc, gyro in imu_data:
            all_measurements.append((timestamp, 'imu', (acc, gyro)))
        
        for timestamp, left_img, right_img in camera_data:
            all_measurements.append((timestamp, 'camera', (left_img, right_img)))
        
        all_measurements.sort(key=lambda x: x[0])
        
        # Process measurements
        last_imu_time = None
        last_imu_measurement = None
        
        for timestamp, sensor_type, measurement in all_measurements:
            if sensor_type == 'imu':
                # Store IMU measurement for prediction
                last_imu_time = timestamp
                last_imu_measurement = measurement
                
            elif sensor_type == 'camera':
                # Predict using IMU if available
                if last_imu_time is not None and last_imu_measurement is not None:
                    dt = timestamp - last_imu_time
                    if dt > 0:
                        self.predict(last_imu_measurement, dt)
                        last_imu_time = timestamp
                
                # Update using camera
                left_img, right_img = measurement
                self.update(left_img, right_img)
    
    def get_current_pose(self):
        """Get current pose estimate."""
        return self.state_model.get_pose_from_state(self.state)
    
    def get_current_velocity(self):
        """Get current velocity estimate."""
        return self.state_model.get_velocity_from_state(self.state)
    
    def get_current_bias(self):
        """Get current bias estimates."""
        return self.state_model.get_bias_from_state(self.state)
    
    def get_trajectory(self):
        """Get trajectory history."""
        return self.trajectory
    
    def get_covariance_history(self):
        """Get covariance history."""
        return self.covariance_history
    
    def get_feature_history(self):
        """Get feature tracking history."""
        return self.feature_history
    
    def compute_position_error(self, ground_truth_trajectory):
        """
        Compute position error compared to ground truth.
        
        Args:
            ground_truth_trajectory: Ground truth trajectory
            
        Returns:
            position_error: RMS position error
        """
        estimated_trajectory = self.get_trajectory()
        estimated_positions = np.array([pose[0] for pose in estimated_trajectory])
        
        if len(ground_truth_trajectory) != len(estimated_positions):
            min_len = min(len(ground_truth_trajectory), len(estimated_positions))
            ground_truth_positions = ground_truth_trajectory[:min_len]
            estimated_positions = estimated_positions[:min_len]
        else:
            ground_truth_positions = ground_truth_trajectory
        
        position_errors = np.linalg.norm(estimated_positions - ground_truth_positions, axis=1)
        return np.sqrt(np.mean(position_errors**2))
    
    def compute_orientation_error(self, ground_truth_orientations):
        """
        Compute orientation error compared to ground truth.
        
        Args:
            ground_truth_orientations: Ground truth orientations (quaternions)
            
        Returns:
            orientation_error: RMS orientation error in degrees
        """
        estimated_trajectory = self.get_trajectory()
        estimated_orientations = np.array([pose[1] for pose in estimated_trajectory])
        
        if len(ground_truth_orientations) != len(estimated_orientations):
            min_len = min(len(ground_truth_orientations), len(estimated_orientations))
            ground_truth_orientations = ground_truth_orientations[:min_len]
            estimated_orientations = estimated_orientations[:min_len]
        
        # Compute quaternion error
        orientation_errors = []
        for q_est, q_gt in zip(estimated_orientations, ground_truth_orientations):
            # Quaternion error
            q_error = quaternion_multiply(q_est, quaternion_conjugate(q_gt))
            
            # Convert to angle error
            angle_error = 2 * np.arccos(np.clip(abs(q_error[0]), 0, 1))
            orientation_errors.append(np.degrees(angle_error))
        
        return np.sqrt(np.mean(np.array(orientation_errors)**2))
    
    def reset(self, initial_pose=None, initial_velocity=None, initial_bias=None):
        """Reset the filter to initial state."""
        if initial_pose is None:
            initial_pose = (np.zeros(3), np.array([1, 0, 0, 0]))
        
        if initial_velocity is None:
            initial_velocity = np.zeros(3)
        
        if initial_bias is None:
            initial_bias = (np.zeros(3), np.zeros(3))
        
        acc_bias, gyro_bias = initial_bias
        self.state = self.state_model.get_state_vector(initial_pose, initial_velocity, 
                                                      acc_bias, gyro_bias)
        self.P = np.eye(16) * 0.1
        
        # Clear history
        self.trajectory = []
        self.covariance_history = []
        self.feature_history = []
        
        # Reset measurement model
        self.measurement_model.prev_features = None
        self.measurement_model.prev_descriptors = None
        self.measurement_model.prev_points_3d = None
