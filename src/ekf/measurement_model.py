"""
Measurement model for Visual-Inertial SLAM EKF.
Handles stereo camera observations and feature tracking.
"""

import numpy as np
import cv2
import sys
import os
sys.path.append(os.path.join(os.path.dirname(__file__), '..'))
from utils.geometry import *


class MeasurementModel:
    """
    Measurement model for stereo camera observations.
    Handles feature detection, matching, and triangulation.
    """
    
    def __init__(self, camera_matrix, baseline, feature_detector='ORB'):
        """
        Initialize measurement model.
        
        Args:
            camera_matrix: 3x3 camera intrinsic matrix
            baseline: Stereo camera baseline
            feature_detector: Feature detector type ('ORB', 'SIFT', etc.)
        """
        self.K = camera_matrix
        self.baseline = baseline
        
        # Initialize feature detector
        if feature_detector == 'ORB':
            self.detector = cv2.ORB_create(nfeatures=1000)
        elif feature_detector == 'SIFT':
            self.detector = cv2.SIFT_create(nfeatures=1000)
        else:
            raise ValueError(f"Unsupported feature detector: {feature_detector}")
        
        # Feature matcher
        if feature_detector == 'ORB':
            self.matcher = cv2.BFMatcher(cv2.NORM_HAMMING, crossCheck=True)
        else:
            self.matcher = cv2.BFMatcher(cv2.NORM_L2, crossCheck=True)
        
        # Store previous features for tracking
        self.prev_features = None
        self.prev_descriptors = None
        self.prev_points_3d = None
        
    def detect_features(self, image):
        """Detect features in image."""
        keypoints, descriptors = self.detector.detectAndCompute(image, None)
        points = np.array([kp.pt for kp in keypoints])
        return points, descriptors, keypoints
    
    def match_features(self, desc1, desc2):
        """Match features between two images."""
        if desc1 is None or desc2 is None:
            return [], []
        
        matches = self.matcher.match(desc1, desc2)
        matches = sorted(matches, key=lambda x: x.distance)
        
        # Filter good matches
        good_matches = [m for m in matches if m.distance < 50]
        
        if len(good_matches) < 10:
            return [], []
        
        # Extract matched points
        src_pts = np.float32([self.prev_keypoints[m.queryIdx].pt for m in good_matches])
        dst_pts = np.float32([self.keypoints[m.trainIdx].pt for m in good_matches])
        
        return src_pts, dst_pts
    
    def track_features(self, left_image, right_image):
        """
        Track features between stereo images and previous frame.
        
        Args:
            left_image: Left camera image
            right_image: Right camera image
            
        Returns:
            tracked_features: Dictionary with tracked feature information
        """
        # Detect features in current frame
        left_points, left_desc, left_kp = self.detect_features(left_image)
        right_points, right_desc, right_kp = self.detect_features(right_image)
        
        # Store current keypoints for next iteration
        self.keypoints = left_kp
        
        # Match between left and right images (stereo matching)
        stereo_matches = self.matcher.match(left_desc, right_desc)
        stereo_matches = sorted(stereo_matches, key=lambda x: x.distance)
        good_stereo = [m for m in stereo_matches if m.distance < 50]
        
        if len(good_stereo) < 10:
            return self._empty_tracking_result()
        
        # Extract stereo correspondences
        left_stereo_pts = np.float32([left_kp[m.queryIdx].pt for m in good_stereo])
        right_stereo_pts = np.float32([right_kp[m.trainIdx].pt for m in good_stereo])
        
        # Triangulate 3D points
        points_3d = triangulate_stereo(left_stereo_pts, right_stereo_pts, 
                                     self.K, self.baseline)
        
        # Track features from previous frame
        if self.prev_features is not None:
            src_pts, dst_pts = self.match_features(self.prev_descriptors, left_desc)
            
            if len(src_pts) > 5:
                # Find corresponding 3D points
                tracked_3d = []
                tracked_2d = []
                
                for i, (src_pt, dst_pt) in enumerate(zip(src_pts, dst_pts)):
                    # Find closest previous 3D point
                    if self.prev_points_3d is not None and len(self.prev_points_3d) > 0:
                        distances = np.linalg.norm(self.prev_features - src_pt, axis=1)
                        closest_idx = np.argmin(distances)
                        
                        # Ensure index is within bounds
                        if closest_idx < len(self.prev_points_3d) and distances[closest_idx] < 10:  # Threshold for matching
                            tracked_3d.append(self.prev_points_3d[closest_idx])
                            tracked_2d.append(dst_pt)
                
                if len(tracked_3d) > 5:
                    tracked_3d = np.array(tracked_3d)
                    tracked_2d = np.array(tracked_2d)
                    
                    return {
                        'tracked_3d': tracked_3d,
                        'tracked_2d': tracked_2d,
                        'new_3d': points_3d,
                        'new_2d': left_stereo_pts,
                        'success': True
                    }
        
        # Store current features for next iteration
        self.prev_features = left_stereo_pts
        self.prev_descriptors = left_desc
        self.prev_points_3d = points_3d
        self.prev_keypoints = left_kp
        
        return {
            'tracked_3d': np.empty((0, 3)),
            'tracked_2d': np.empty((0, 2)),
            'new_3d': points_3d,
            'new_2d': left_stereo_pts,
            'success': True
        }
    
    def _empty_tracking_result(self):
        """Return empty tracking result."""
        return {
            'tracked_3d': np.empty((0, 3)),
            'tracked_2d': np.empty((0, 2)),
            'new_3d': np.empty((0, 3)),
            'new_2d': np.empty((0, 2)),
            'success': False
        }
    
    def compute_measurement_jacobian(self, state, points_3d):
        """
        Compute measurement Jacobian H for stereo observations.
        
        Args:
            state: Current state vector
            points_3d: 3D points in world coordinates
            
        Returns:
            Jacobian matrix H
        """
        if len(points_3d) == 0:
            return np.empty((0, 16))
        
        pose = state[0:7]  # position and quaternion
        p, q = pose[0:3], pose[3:7]
        R = quaternion_to_rotation_matrix(q)
        
        # Transform points to camera frame
        points_cam = (R @ (points_3d - p).T).T
        
        # Compute Jacobian for each point
        H_list = []
        for point_cam in points_cam:
            H_point = self._compute_point_jacobian(point_cam, R, p, q)
            H_list.append(H_point)
        
        return np.vstack(H_list)
    
    def _compute_point_jacobian(self, point_cam, R, p, q):
        """Compute Jacobian for a single 3D point."""
        x, y, z = point_cam
        
        if abs(z) < 1e-6:
            return np.zeros((2, 16))
        
        # Projection derivatives
        fx = self.K[0, 0]
        fy = self.K[1, 1]
        cx = self.K[0, 2]
        cy = self.K[1, 2]
        
        # Image coordinates
        u = fx * x / z + cx
        v = fy * y / z + cy
        
        # Derivatives w.r.t. camera coordinates
        du_dx = fx / z
        du_dy = 0
        du_dz = -fx * x / (z**2)
        
        dv_dx = 0
        dv_dy = fy / z
        dv_dz = -fy * y / (z**2)
        
        # Derivatives w.r.t. world coordinates
        J_cam = np.array([[du_dx, du_dy, du_dz],
                         [dv_dx, dv_dy, dv_dz]])
        
        # Derivatives w.r.t. pose (simplified)
        H_pose = np.zeros((2, 7))
        
        # Position derivatives
        H_pose[:, 0:3] = -J_cam @ R
        
        # Orientation derivatives (simplified)
        # In practice, this involves quaternion derivatives
        H_pose[:, 3:7] = np.zeros((2, 4))
        
        # Full Jacobian (only pose components)
        H = np.zeros((2, 16))
        H[:, 0:7] = H_pose
        
        return H
    
    def compute_measurement_noise_R(self, num_points, pixel_std=1.0):
        """
        Compute measurement noise covariance matrix.
        
        Args:
            num_points: Number of tracked points
            pixel_std: Pixel noise standard deviation
            
        Returns:
            Measurement noise covariance matrix R
        """
        # Each point contributes 2 measurements (u, v)
        measurement_dim = 2 * num_points
        R = np.eye(measurement_dim) * (pixel_std**2)
        return R
    
    def predict_measurements(self, state, points_3d):
        """
        Predict measurements for given state and 3D points.
        
        Args:
            state: Current state vector
            points_3d: 3D points in world coordinates
            
        Returns:
            Predicted measurements (image coordinates)
        """
        if len(points_3d) == 0:
            return np.empty((0, 2))
        
        pose = state[0:7]
        return project_points(points_3d, self.K, pose)
    
    def compute_reprojection_error(self, state, points_3d, measurements):
        """
        Compute reprojection error for given state and measurements.
        
        Args:
            state: Current state vector
            points_3d: 3D points in world coordinates
            measurements: Observed image coordinates
            
        Returns:
            Reprojection error
        """
        predicted = self.predict_measurements(state, points_3d)
        if len(predicted) == 0:
            return np.inf
        
        error = np.linalg.norm(measurements - predicted, axis=1)
        return np.mean(error)
