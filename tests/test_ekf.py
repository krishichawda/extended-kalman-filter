"""
Basic tests for the EKF-SLAM system.
"""

import numpy as np
import unittest
import sys
import os

# Add src to path
sys.path.append(os.path.join(os.path.dirname(__file__), '..', 'src'))

from ekf import EKFSLAM
from simulation.data_generator import DataGenerator
from utils.geometry import *


class TestEKFSLAM(unittest.TestCase):
    """Test cases for EKF-SLAM system."""
    
    def setUp(self):
        """Set up test fixtures."""
        # Camera parameters
        self.camera_matrix = np.array([
            [525.0, 0, 320.0],
            [0, 525.0, 240.0],
            [0, 0, 1]
        ])
        self.baseline = 0.12
        
        # Initialize EKF-SLAM
        self.ekf_slam = EKFSLAM(
            camera_matrix=self.camera_matrix,
            baseline=self.baseline
        )
        
        # Initialize data generator
        self.data_generator = DataGenerator(
            camera_matrix=self.camera_matrix,
            baseline=self.baseline
        )
    
    def test_initialization(self):
        """Test EKF-SLAM initialization."""
        self.assertIsNotNone(self.ekf_slam)
        self.assertEqual(len(self.ekf_slam.state), 16)
        self.assertEqual(self.ekf_slam.P.shape, (16, 16))
    
    def test_state_components(self):
        """Test state component extraction."""
        pose, velocity, bias_acc, bias_gyro = self.ekf_slam.state_model.get_state_components(
            self.ekf_slam.state
        )
        
        self.assertEqual(len(pose[0]), 3)  # position
        self.assertEqual(len(pose[1]), 4)  # quaternion
        self.assertEqual(len(velocity), 3)
        self.assertEqual(len(bias_acc), 3)
        self.assertEqual(len(bias_gyro), 3)
    
    def test_quaternion_normalization(self):
        """Test quaternion normalization."""
        q = np.array([1.0, 0.1, 0.2, 0.3])
        q_normalized = normalize_quaternion(q)
        
        # Check unit norm
        self.assertAlmostEqual(np.linalg.norm(q_normalized), 1.0, places=6)
    
    def test_rotation_matrix_conversion(self):
        """Test rotation matrix and quaternion conversion."""
        # Test identity rotation
        R_identity = np.eye(3)
        q_identity = rotation_matrix_to_quaternion(R_identity)
        R_reconstructed = quaternion_to_rotation_matrix(q_identity)
        
        np.testing.assert_array_almost_equal(R_identity, R_reconstructed, decimal=6)
        
        # Test 90-degree rotation around Z-axis
        R_z90 = np.array([[0, -1, 0], [1, 0, 0], [0, 0, 1]])
        q_z90 = rotation_matrix_to_quaternion(R_z90)
        R_reconstructed = quaternion_to_rotation_matrix(q_z90)
        
        np.testing.assert_array_almost_equal(R_z90, R_reconstructed, decimal=6)
    
    def test_se3_operations(self):
        """Test SE(3) operations."""
        # Test pose composition
        pose1 = (np.array([1, 0, 0]), np.array([1, 0, 0, 0]))  # Identity
        pose2 = (np.array([0, 1, 0]), np.array([1, 0, 0, 0]))  # Translation only
        
        pose_composed = se3_compose(pose1, pose2)
        expected_position = np.array([1, 1, 0])
        
        np.testing.assert_array_almost_equal(pose_composed[0], expected_position, decimal=6)
    
    def test_prediction_step(self):
        """Test IMU prediction step."""
        # Initial state
        initial_state = self.ekf_slam.state.copy()
        
        # IMU measurement
        acc = np.array([0, 0, 9.81])  # Gravity
        gyro = np.array([0, 0, 0])    # No rotation
        imu_measurement = (acc, gyro)
        
        # Predict
        self.ekf_slam.predict(imu_measurement, dt=0.01)
        
        # Check that state changed
        self.assertFalse(np.array_equal(initial_state, self.ekf_slam.state))
        
        # Check that trajectory was updated
        self.assertEqual(len(self.ekf_slam.trajectory), 1)
    
    def test_data_generator(self):
        """Test data generator."""
        # Generate trajectory
        trajectory = self.data_generator.generate_trajectory(duration=1.0, trajectory_type='circle')
        
        self.assertGreater(len(trajectory), 0)
        
        # Check trajectory structure
        for timestamp, position, quaternion in trajectory:
            self.assertIsInstance(timestamp, float)
            self.assertEqual(len(position), 3)
            self.assertEqual(len(quaternion), 4)
    
    def test_stereo_triangulation(self):
        """Test stereo triangulation."""
        # Create synthetic stereo correspondences
        left_points = np.array([[320, 240], [400, 200]])
        right_points = np.array([[300, 240], [380, 200]])
        
        # Triangulate
        points_3d = triangulate_stereo(left_points, right_points, self.camera_matrix, self.baseline)
        
        self.assertEqual(points_3d.shape[0], 2)
        self.assertEqual(points_3d.shape[1], 3)
        
        # Check that Z is positive (in front of camera)
        self.assertTrue(np.all(points_3d[:, 2] > 0))
    
    def test_point_projection(self):
        """Test 3D point projection."""
        # 3D point in camera frame
        point_3d = np.array([[0, 0, 5]])  # 5m in front of camera
        
        # Project to image
        point_2d = project_points(point_3d, self.camera_matrix)
        
        self.assertEqual(point_2d.shape[0], 1)
        self.assertEqual(point_2d.shape[1], 2)
        
        # Check that projection is at principal point
        expected_point = np.array([self.camera_matrix[0, 2], self.camera_matrix[1, 2]])
        np.testing.assert_array_almost_equal(point_2d[0], expected_point, decimal=1)
    
    def test_covariance_propagation(self):
        """Test covariance matrix propagation."""
        initial_P = self.ekf_slam.P.copy()
        
        # IMU measurement
        acc = np.array([0, 0, 9.81])
        gyro = np.array([0, 0, 0])
        imu_measurement = (acc, gyro)
        
        # Predict
        self.ekf_slam.predict(imu_measurement, dt=0.01)
        
        # Check that covariance increased (uncertainty grows)
        self.assertTrue(np.all(np.diag(self.ekf_slam.P) >= np.diag(initial_P)))
    
    def test_reset_functionality(self):
        """Test EKF reset functionality."""
        # Modify state
        self.ekf_slam.state[0] = 100.0
        
        # Reset
        self.ekf_slam.reset()
        
        # Check that state is back to initial values
        self.assertAlmostEqual(self.ekf_slam.state[0], 0.0, places=6)
        self.assertEqual(len(self.ekf_slam.trajectory), 0)
        self.assertEqual(len(self.ekf_slam.feature_history), 0)


def run_tests():
    """Run all tests."""
    # Create test suite
    test_suite = unittest.TestLoader().loadTestsFromTestCase(TestEKFSLAM)
    
    # Run tests
    runner = unittest.TextTestRunner(verbosity=2)
    result = runner.run(test_suite)
    
    # Print summary
    print(f"\nTests run: {result.testsRun}")
    print(f"Failures: {len(result.failures)}")
    print(f"Errors: {len(result.errors)}")
    
    if result.failures:
        print("\nFailures:")
        for test, traceback in result.failures:
            print(f"  {test}: {traceback}")
    
    if result.errors:
        print("\nErrors:")
        for test, traceback in result.errors:
            print(f"  {test}: {traceback}")
    
    return result.wasSuccessful()


if __name__ == "__main__":
    success = run_tests()
    sys.exit(0 if success else 1)
