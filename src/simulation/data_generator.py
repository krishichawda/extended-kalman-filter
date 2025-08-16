"""
Data generator for synthetic Visual-Inertial SLAM data.
Generates IMU and stereo camera measurements for testing.
"""

import numpy as np
import cv2
import sys
import os
sys.path.append(os.path.join(os.path.dirname(__file__), '..'))
from utils.geometry import *


class DataGenerator:
    """
    Generate synthetic IMU and stereo camera data for testing SLAM.
    """
    
    def __init__(self, camera_matrix, baseline, image_size=(640, 480), 
                 num_features=100, feature_spread=10.0):
        """
        Initialize data generator.
        
        Args:
            camera_matrix: 3x3 camera intrinsic matrix
            baseline: Stereo camera baseline
            image_size: Image dimensions (width, height)
            num_features: Number of 3D features to generate
            feature_spread: Spatial spread of features
        """
        self.K = camera_matrix
        self.baseline = baseline
        self.image_size = image_size
        self.num_features = num_features
        self.feature_spread = feature_spread
        
        # Generate 3D features
        self.features_3d = self._generate_3d_features()
        
        # Noise parameters
        self.acc_noise_std = 0.1
        self.gyro_noise_std = 0.01
        self.acc_bias_std = 0.001
        self.gyro_bias_std = 0.001
        self.pixel_noise_std = 1.0
        
        # Initialize biases
        self.acc_bias = np.random.normal(0, self.acc_bias_std, 3)
        self.gyro_bias = np.random.normal(0, self.gyro_bias_std, 3)
        
    def _generate_3d_features(self):
        """Generate random 3D features in the environment."""
        # Generate features in a cube around the origin
        features = np.random.uniform(-self.feature_spread, self.feature_spread, 
                                   (self.num_features, 3))
        
        # Ensure features are in front of the camera
        features[:, 2] = np.abs(features[:, 2]) + 2.0
        
        return features
    
    def generate_trajectory(self, duration=30.0, dt=0.01, trajectory_type='circle'):
        """
        Generate a trajectory for testing.
        
        Args:
            duration: Trajectory duration in seconds
            dt: Time step
            trajectory_type: Type of trajectory ('circle', 'figure8', 'straight')
            
        Returns:
            trajectory: List of (timestamp, position, quaternion) tuples
        """
        timestamps = np.arange(0, duration, dt)
        trajectory = []
        
        for t in timestamps:
            if trajectory_type == 'circle':
                # Circular trajectory
                radius = 5.0
                omega = 2 * np.pi / 10.0  # 10 seconds per circle
                
                x = radius * np.cos(omega * t)
                y = radius * np.sin(omega * t)
                z = 0.0
                
                # Orientation (always facing center)
                yaw = omega * t + np.pi
                pitch = 0.0
                roll = 0.0
                
            elif trajectory_type == 'figure8':
                # Figure-8 trajectory
                a = 3.0
                omega = 2 * np.pi / 15.0
                
                x = a * np.sin(omega * t)
                y = a * np.sin(omega * t) * np.cos(omega * t)
                z = 0.0
                
                # Orientation
                yaw = np.arctan2(np.cos(omega * t)**2 - np.sin(omega * t)**2, 
                               np.cos(omega * t))
                pitch = 0.0
                roll = 0.0
                
            elif trajectory_type == 'straight':
                # Straight line trajectory
                velocity = 1.0  # m/s
                x = velocity * t
                y = 0.0
                z = 0.0
                
                # Orientation
                yaw = 0.0
                pitch = 0.0
                roll = 0.0
                
            else:
                raise ValueError(f"Unknown trajectory type: {trajectory_type}")
            
            # Convert to quaternion
            R = euler_to_rotation_matrix([roll, pitch, yaw])
            q = rotation_matrix_to_quaternion(R)
            
            trajectory.append((t, np.array([x, y, z]), q))
        
        return trajectory
    
    def generate_imu_data(self, trajectory, imu_rate=100.0):
        """
        Generate IMU data from trajectory.
        
        Args:
            trajectory: List of (timestamp, position, quaternion) tuples
            imu_rate: IMU sampling rate in Hz
            
        Returns:
            imu_data: List of (timestamp, accelerometer, gyroscope) tuples
        """
        imu_data = []
        dt_imu = 1.0 / imu_rate
        
        for i in range(len(trajectory) - 1):
            t1, p1, q1 = trajectory[i]
            t2, p2, q2 = trajectory[i + 1]
            
            # Compute velocity and acceleration
            velocity = (p2 - p1) / (t2 - t1)
            
            if i > 0:
                t0, p0, q0 = trajectory[i - 1]
                velocity_prev = (p1 - p0) / (t1 - t0)
                acceleration = (velocity - velocity_prev) / (t2 - t0)
            else:
                acceleration = np.zeros(3)
            
            # Convert acceleration to body frame
            R = quaternion_to_rotation_matrix(q1)
            acc_body = R.T @ acceleration
            
            # Add gravity
            gravity_world = np.array([0, 0, -9.81])
            gravity_body = R.T @ gravity_world
            acc_body += gravity_body
            
            # Compute angular velocity from quaternion difference
            if i > 0:
                q_diff = quaternion_multiply(q2, quaternion_conjugate(q1))
                # Simplified angular velocity computation
                omega_body = np.array([q_diff[1], q_diff[2], q_diff[3]]) * 2.0 / (t2 - t1)
            else:
                omega_body = np.zeros(3)
            
            # Add noise and bias
            acc_noise = np.random.normal(0, self.acc_noise_std, 3)
            gyro_noise = np.random.normal(0, self.gyro_noise_std, 3)
            
            acc_measured = acc_body + self.acc_bias + acc_noise
            gyro_measured = omega_body + self.gyro_bias + gyro_noise
            
            imu_data.append((t1, acc_measured, gyro_measured))
        
        return imu_data
    
    def generate_camera_data(self, trajectory, camera_rate=10.0):
        """
        Generate stereo camera data from trajectory.
        
        Args:
            trajectory: List of (timestamp, position, quaternion) tuples
            camera_rate: Camera sampling rate in Hz
            
        Returns:
            camera_data: List of (timestamp, left_image, right_image) tuples
        """
        camera_data = []
        dt_camera = 1.0 / camera_rate
        
        # Sample trajectory at camera rate
        camera_timestamps = np.arange(0, trajectory[-1][0], dt_camera)
        
        for t in camera_timestamps:
            # Find closest trajectory point
            closest_idx = np.argmin([abs(traj[0] - t) for traj in trajectory])
            _, position, quaternion = trajectory[closest_idx]
            
            # Generate stereo images
            left_image, right_image = self._generate_stereo_images(position, quaternion)
            
            camera_data.append((t, left_image, right_image))
        
        return camera_data
    
    def _generate_stereo_images(self, position, quaternion):
        """
        Generate synthetic stereo images.
        
        Args:
            position: Camera position
            quaternion: Camera orientation
            
        Returns:
            left_image, right_image: Synthetic stereo images
        """
        # Create blank images
        left_image = np.zeros((self.image_size[1], self.image_size[0]), dtype=np.uint8)
        right_image = np.zeros((self.image_size[1], self.image_size[0]), dtype=np.uint8)
        
        # Transform features to camera frame
        R = quaternion_to_rotation_matrix(quaternion)
        features_cam = (R @ (self.features_3d - position).T).T
        
        # Project to left camera
        left_points = project_points(features_cam, self.K)
        
        # Project to right camera (with baseline offset)
        features_right = features_cam.copy()
        features_right[:, 0] -= self.baseline
        right_points = project_points(features_right, self.K)
        
        # Draw features as circles
        for left_pt, right_pt in zip(left_points, right_points):
            # Check if point is in image
            if (0 <= left_pt[0] < self.image_size[0] and 
                0 <= left_pt[1] < self.image_size[1]):
                cv2.circle(left_image, (int(left_pt[0]), int(left_pt[1])), 3, 255, -1)
            
            if (0 <= right_pt[0] < self.image_size[0] and 
                0 <= right_pt[1] < self.image_size[1]):
                cv2.circle(right_image, (int(right_pt[0]), int(right_pt[1])), 3, 255, -1)
        
        # Add noise to images
        left_noise = np.random.normal(0, self.pixel_noise_std, left_image.shape)
        right_noise = np.random.normal(0, self.pixel_noise_std, right_image.shape)
        
        left_image = np.clip(left_image.astype(float) + left_noise, 0, 255).astype(np.uint8)
        right_image = np.clip(right_image.astype(float) + right_noise, 0, 255).astype(np.uint8)
        
        return left_image, right_image
    
    def generate_ground_truth(self, trajectory):
        """
        Generate ground truth data from trajectory.
        
        Args:
            trajectory: List of (timestamp, position, quaternion) tuples
            
        Returns:
            ground_truth: Dictionary with ground truth data
        """
        positions = np.array([pose[1] for pose in trajectory])
        quaternions = np.array([pose[2] for pose in trajectory])
        
        return {
            'positions': positions,
            'quaternions': quaternions,
            'timestamps': [pose[0] for pose in trajectory]
        }
    
    def generate_dataset(self, duration=30.0, imu_rate=100.0, camera_rate=10.0, 
                        trajectory_type='circle'):
        """
        Generate complete dataset for testing.
        
        Args:
            duration: Dataset duration in seconds
            imu_rate: IMU sampling rate in Hz
            camera_rate: Camera sampling rate in Hz
            trajectory_type: Type of trajectory
            
        Returns:
            dataset: Dictionary with all generated data
        """
        # Generate trajectory
        trajectory = self.generate_trajectory(duration, 1.0/camera_rate, trajectory_type)
        
        # Generate sensor data
        imu_data = self.generate_imu_data(trajectory, imu_rate)
        camera_data = self.generate_camera_data(trajectory, camera_rate)
        
        # Generate ground truth
        ground_truth = self.generate_ground_truth(trajectory)
        
        return {
            'imu_data': imu_data,
            'camera_data': camera_data,
            'ground_truth': ground_truth,
            'trajectory': trajectory,
            'features_3d': self.features_3d
        }
    
    def save_dataset(self, dataset, filepath):
        """
        Save dataset to file.
        
        Args:
            dataset: Dataset dictionary
            filepath: Path to save file
        """
        import pickle
        
        with open(filepath, 'wb') as f:
            pickle.dump(dataset, f)
    
    def load_dataset(self, filepath):
        """
        Load dataset from file.
        
        Args:
            filepath: Path to dataset file
            
        Returns:
            dataset: Loaded dataset dictionary
        """
        import pickle
        
        with open(filepath, 'rb') as f:
            dataset = pickle.load(f)
        
        return dataset
