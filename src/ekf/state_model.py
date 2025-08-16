"""
State model for Visual-Inertial SLAM EKF.
Handles SE(3) kinematics and state representation.
"""

import numpy as np
import sys
import os
sys.path.append(os.path.join(os.path.dirname(__file__), '..'))
from utils.geometry import *


class StateModel:
    """
    State model for Visual-Inertial SLAM.
    
    State vector: [p, q, v, b_a, b_g]
    - p: position (3x1)
    - q: orientation quaternion (4x1)
    - v: velocity (3x1)
    - b_a: accelerometer bias (3x1)
    - b_g: gyroscope bias (3x1)
    """
    
    def __init__(self, gravity=np.array([0, 0, -9.81])):
        self.gravity = gravity
        self.state_dim = 16  # 3 + 4 + 3 + 3 + 3
        self.pose_dim = 7    # 3 + 4
        
    def get_state_vector(self, pose, velocity, bias_acc, bias_gyro):
        """Convert state components to state vector."""
        p, q = pose
        return np.concatenate([p, q, velocity, bias_acc, bias_gyro])
    
    def get_state_components(self, state):
        """Extract state components from state vector."""
        p = state[0:3]
        q = state[3:7]
        velocity = state[7:10]
        bias_acc = state[10:13]
        bias_gyro = state[13:16]
        return (p, q), velocity, bias_acc, bias_gyro
    
    def predict_state(self, state, imu_measurement, dt):
        """
        Predict next state using IMU measurements and SE(3) kinematics.
        
        Args:
            state: Current state vector
            imu_measurement: (acc, gyro) tuple
            dt: Time step
            
        Returns:
            Predicted state vector
        """
        (p, q), v, b_a, b_g = self.get_state_components(state)
        acc, gyro = imu_measurement
        
        # Remove bias from measurements
        acc_corrected = acc - b_a
        gyro_corrected = gyro - b_g
        
        # Predict position
        p_pred = p + v * dt + 0.5 * self.gravity * dt**2
        
        # Predict velocity
        R = quaternion_to_rotation_matrix(q)
        acc_world = R @ acc_corrected + self.gravity
        v_pred = v + acc_world * dt
        
        # Predict orientation using quaternion integration
        q_pred = self._integrate_quaternion(q, gyro_corrected, dt)
        
        # Bias remains constant (random walk model)
        b_a_pred = b_a
        b_g_pred = b_g
        
        return self.get_state_vector((p_pred, q_pred), v_pred, b_a_pred, b_g_pred)
    
    def _integrate_quaternion(self, q, omega, dt):
        """Integrate angular velocity to update quaternion."""
        # Convert to quaternion derivative
        omega_norm = np.linalg.norm(omega)
        if omega_norm < 1e-6:
            return q
        
        # Quaternion derivative
        omega_quat = np.array([0, omega[0], omega[1], omega[2]])
        q_dot = 0.5 * quaternion_multiply(q, omega_quat)
        
        # First-order integration
        q_new = q + q_dot * dt
        return normalize_quaternion(q_new)
    
    def compute_jacobian_F(self, state, imu_measurement, dt):
        """
        Compute state transition Jacobian F.
        
        Args:
            state: Current state vector
            imu_measurement: (acc, gyro) tuple
            dt: Time step
            
        Returns:
            Jacobian matrix F (16x16)
        """
        (p, q), v, b_a, b_g = self.get_state_components(state)
        acc, gyro = imu_measurement
        
        # Remove bias
        acc_corrected = acc - b_a
        gyro_corrected = gyro - b_g
        
        R = quaternion_to_rotation_matrix(q)
        
        # Initialize Jacobian
        F = np.eye(16)
        
        # Position derivatives
        F[0:3, 7:10] = np.eye(3) * dt  # dp/dv
        
        # Velocity derivatives
        F[7:10, 3:7] = self._compute_dv_dq(q, acc_corrected, dt)  # dv/dq
        F[7:10, 10:13] = -R * dt  # dv/db_a
        
        # Orientation derivatives
        F[3:7, 3:7] = self._compute_dq_dq(q, gyro_corrected, dt)  # dq/dq
        F[3:7, 13:16] = self._compute_dq_db_g(q, dt)  # dq/db_g
        
        return F
    
    def _compute_dv_dq(self, q, acc, dt):
        """Compute derivative of velocity w.r.t. quaternion."""
        # This is a simplified version - in practice, this is more complex
        # For now, we'll use a numerical approximation
        eps = 1e-6
        result = np.zeros((3, 4))
        
        for i in range(4):
            q_pert = q.copy()
            q_pert[i] += eps
            q_pert = normalize_quaternion(q_pert)
            
            R_pert = quaternion_to_rotation_matrix(q_pert)
            R = quaternion_to_rotation_matrix(q)
            
            diff = (R_pert - R) @ acc * dt
            result[:, i] = diff / eps
            
        return result
    
    def _compute_dq_dq(self, q, omega, dt):
        """Compute derivative of quaternion w.r.t. quaternion."""
        # Simplified quaternion Jacobian
        omega_norm = np.linalg.norm(omega)
        if omega_norm < 1e-6:
            return np.eye(4)
        
        # Quaternion Jacobian for small rotations
        omega_hat = skew_symmetric(omega)
        J = np.eye(4) + 0.5 * dt * np.array([
            [0, -omega[0], -omega[1], -omega[2]],
            [omega[0], 0, omega[2], -omega[1]],
            [omega[1], -omega[2], 0, omega[0]],
            [omega[2], omega[1], -omega[0], 0]
        ])
        
        return J
    
    def _compute_dq_db_g(self, q, dt):
        """Compute derivative of quaternion w.r.t. gyroscope bias."""
        # Simplified - in practice, this involves quaternion derivatives
        return -0.5 * dt * np.array([
            [0, -1, 0],
            [1, 0, 0],
            [0, 0, -1],
            [0, 0, 1]
        ])
    
    def compute_process_noise_Q(self, dt, acc_std, gyro_std, acc_bias_std, gyro_bias_std):
        """
        Compute process noise covariance matrix.
        
        Args:
            dt: Time step
            acc_std: Accelerometer noise standard deviation
            gyro_std: Gyroscope noise standard deviation
            acc_bias_std: Accelerometer bias random walk standard deviation
            gyro_bias_std: Gyroscope bias random walk standard deviation
            
        Returns:
            Process noise covariance matrix Q (16x16)
        """
        Q = np.zeros((16, 16))
        
        # Position noise (from velocity integration)
        Q[0:3, 0:3] = np.eye(3) * (acc_std**2) * dt**4 / 4
        
        # Velocity noise (from accelerometer)
        Q[7:10, 7:10] = np.eye(3) * (acc_std**2) * dt**2
        
        # Orientation noise (from gyroscope)
        Q[3:7, 3:7] = np.eye(4) * (gyro_std**2) * dt**2 / 4
        
        # Bias random walk
        Q[10:13, 10:13] = np.eye(3) * (acc_bias_std**2) * dt
        Q[13:16, 13:16] = np.eye(3) * (gyro_bias_std**2) * dt
        
        return Q
    
    def get_pose_from_state(self, state):
        """Extract pose from state vector."""
        p, q = state[0:3], state[3:7]
        return p, q
    
    def get_velocity_from_state(self, state):
        """Extract velocity from state vector."""
        return state[7:10]
    
    def get_bias_from_state(self, state):
        """Extract biases from state vector."""
        return state[10:13], state[13:16]  # acc_bias, gyro_bias
