"""
Visualization utilities for Visual-Inertial SLAM.
"""

import numpy as np
import matplotlib.pyplot as plt
from mpl_toolkits.mplot3d import Axes3D
import seaborn as sns
import sys
import os
sys.path.append(os.path.join(os.path.dirname(__file__), '..'))
from utils.geometry import *


def plot_trajectory_3d(trajectory, ground_truth=None, title="SLAM Trajectory", 
                      save_path=None, show=True):
    """
    Plot 3D trajectory.
    
    Args:
        trajectory: List of (position, quaternion) tuples
        ground_truth: Ground truth trajectory (optional)
        title: Plot title
        save_path: Path to save figure
        show: Whether to show the plot
    """
    fig = plt.figure(figsize=(12, 8))
    ax = fig.add_subplot(111, projection='3d')
    
    # Extract positions
    positions = np.array([pose[0] for pose in trajectory])
    
    # Plot estimated trajectory
    ax.plot(positions[:, 0], positions[:, 1], positions[:, 2], 
            'b-', linewidth=2, label='Estimated Trajectory')
    
    # Plot ground truth if available
    if ground_truth is not None:
        gt_positions = np.array(ground_truth)
        ax.plot(gt_positions[:, 0], gt_positions[:, 1], gt_positions[:, 2], 
                'r--', linewidth=2, label='Ground Truth')
    
    # Plot start and end points
    ax.scatter(positions[0, 0], positions[0, 1], positions[0, 2], 
              c='green', s=100, marker='o', label='Start')
    ax.scatter(positions[-1, 0], positions[-1, 1], positions[-1, 2], 
              c='red', s=100, marker='s', label='End')
    
    # Set labels and title
    ax.set_xlabel('X (m)')
    ax.set_ylabel('Y (m)')
    ax.set_zlabel('Z (m)')
    ax.set_title(title)
    ax.legend()
    
    # Make axes equal
    max_range = np.array([positions[:, 0].max() - positions[:, 0].min(),
                         positions[:, 1].max() - positions[:, 1].min(),
                         positions[:, 2].max() - positions[:, 2].min()]).max() / 2.0
    
    mid_x = (positions[:, 0].max() + positions[:, 0].min()) * 0.5
    mid_y = (positions[:, 1].max() + positions[:, 1].min()) * 0.5
    mid_z = (positions[:, 2].max() + positions[:, 2].min()) * 0.5
    
    ax.set_xlim(mid_x - max_range, mid_x + max_range)
    ax.set_ylim(mid_y - max_range, mid_y + max_range)
    ax.set_zlim(mid_z - max_range, mid_z + max_range)
    
    if save_path:
        plt.savefig(save_path, dpi=300, bbox_inches='tight')
    
    if show:
        plt.show()
    else:
        plt.close()


def plot_trajectory_2d(trajectory, ground_truth=None, title="SLAM Trajectory (Top View)", 
                      save_path=None, show=True):
    """
    Plot 2D trajectory (top view).
    
    Args:
        trajectory: List of (position, quaternion) tuples
        ground_truth: Ground truth trajectory (optional)
        title: Plot title
        save_path: Path to save figure
        show: Whether to show the plot
    """
    plt.figure(figsize=(10, 8))
    
    # Extract positions
    positions = np.array([pose[0] for pose in trajectory])
    
    # Plot estimated trajectory
    plt.plot(positions[:, 0], positions[:, 1], 'b-', linewidth=2, label='Estimated Trajectory')
    
    # Plot ground truth if available
    if ground_truth is not None:
        gt_positions = np.array(ground_truth)
        plt.plot(gt_positions[:, 0], gt_positions[:, 1], 'r--', linewidth=2, label='Ground Truth')
    
    # Plot start and end points
    plt.scatter(positions[0, 0], positions[0, 1], c='green', s=100, marker='o', label='Start')
    plt.scatter(positions[-1, 0], positions[-1, 1], c='red', s=100, marker='s', label='End')
    
    # Set labels and title
    plt.xlabel('X (m)')
    plt.ylabel('Y (m)')
    plt.title(title)
    plt.legend()
    plt.grid(True, alpha=0.3)
    plt.axis('equal')
    
    if save_path:
        plt.savefig(save_path, dpi=300, bbox_inches='tight')
    
    if show:
        plt.show()
    else:
        plt.close()


def plot_orientation_euler(trajectory, title="Orientation (Euler Angles)", 
                          save_path=None, show=True):
    """
    Plot orientation as Euler angles.
    
    Args:
        trajectory: List of (position, quaternion) tuples
        title: Plot title
        save_path: Path to save figure
        show: Whether to show the plot
    """
    # Convert quaternions to Euler angles
    euler_angles = []
    for pose in trajectory:
        q = pose[1]
        R = quaternion_to_rotation_matrix(q)
        euler = rotation_matrix_to_euler(R)
        euler_angles.append(euler)
    
    euler_angles = np.array(euler_angles)
    
    # Plot
    fig, axes = plt.subplots(3, 1, figsize=(12, 8))
    
    time_steps = np.arange(len(euler_angles))
    
    axes[0].plot(time_steps, np.degrees(euler_angles[:, 0]), 'b-', linewidth=2)
    axes[0].set_ylabel('Roll (deg)')
    axes[0].grid(True, alpha=0.3)
    
    axes[1].plot(time_steps, np.degrees(euler_angles[:, 1]), 'g-', linewidth=2)
    axes[1].set_ylabel('Pitch (deg)')
    axes[1].grid(True, alpha=0.3)
    
    axes[2].plot(time_steps, np.degrees(euler_angles[:, 2]), 'r-', linewidth=2)
    axes[2].set_ylabel('Yaw (deg)')
    axes[2].set_xlabel('Time Step')
    axes[2].grid(True, alpha=0.3)
    
    plt.suptitle(title)
    plt.tight_layout()
    
    if save_path:
        plt.savefig(save_path, dpi=300, bbox_inches='tight')
    
    if show:
        plt.show()
    else:
        plt.close()


def plot_velocity(trajectory, title="Velocity", save_path=None, show=True):
    """
    Plot velocity components.
    
    Args:
        trajectory: List of (position, quaternion) tuples
        title: Plot title
        save_path: Path to save figure
        show: Whether to show the plot
    """
    # Compute velocity from position differences
    positions = np.array([pose[0] for pose in trajectory])
    velocities = np.diff(positions, axis=0)
    
    # Plot
    fig, axes = plt.subplots(3, 1, figsize=(12, 8))
    
    time_steps = np.arange(len(velocities))
    
    axes[0].plot(time_steps, velocities[:, 0], 'b-', linewidth=2)
    axes[0].set_ylabel('Vx (m/s)')
    axes[0].grid(True, alpha=0.3)
    
    axes[1].plot(time_steps, velocities[:, 1], 'g-', linewidth=2)
    axes[1].set_ylabel('Vy (m/s)')
    axes[1].grid(True, alpha=0.3)
    
    axes[2].plot(time_steps, velocities[:, 2], 'r-', linewidth=2)
    axes[2].set_ylabel('Vz (m/s)')
    axes[2].set_xlabel('Time Step')
    axes[2].grid(True, alpha=0.3)
    
    plt.suptitle(title)
    plt.tight_layout()
    
    if save_path:
        plt.savefig(save_path, dpi=300, bbox_inches='tight')
    
    if show:
        plt.show()
    else:
        plt.close()


def plot_covariance_ellipses(trajectory, covariance_history, title="Position Uncertainty", 
                            save_path=None, show=True):
    """
    Plot position uncertainty as covariance ellipses.
    
    Args:
        trajectory: List of (position, quaternion) tuples
        covariance_history: List of covariance matrices
        title: Plot title
        save_path: Path to save figure
        show: Whether to show the plot
    """
    plt.figure(figsize=(10, 8))
    
    # Extract positions
    positions = np.array([pose[0] for pose in trajectory])
    
    # Plot trajectory
    plt.plot(positions[:, 0], positions[:, 1], 'b-', linewidth=2, label='Trajectory')
    
    # Plot covariance ellipses at regular intervals
    step = max(1, len(positions) // 20)  # Show 20 ellipses max
    
    for i in range(0, len(positions), step):
        if i < len(covariance_history):
            # Extract position covariance
            P_pos = covariance_history[i][0:2, 0:2]
            
            # Compute ellipse
            eigenvals, eigenvecs = np.linalg.eigh(P_pos)
            
            # Create ellipse points
            theta = np.linspace(0, 2*np.pi, 100)
            ellipse = np.array([np.cos(theta), np.sin(theta)])
            
            # Scale by eigenvalues
            ellipse = eigenvecs @ np.diag(np.sqrt(eigenvals)) @ ellipse
            
            # Translate to position
            ellipse[0, :] += positions[i, 0]
            ellipse[1, :] += positions[i, 1]
            
            # Plot ellipse
            plt.plot(ellipse[0, :], ellipse[1, :], 'r-', alpha=0.3, linewidth=1)
    
    # Plot start and end points
    plt.scatter(positions[0, 0], positions[0, 1], c='green', s=100, marker='o', label='Start')
    plt.scatter(positions[-1, 0], positions[-1, 1], c='red', s=100, marker='s', label='End')
    
    plt.xlabel('X (m)')
    plt.ylabel('Y (m)')
    plt.title(title)
    plt.legend()
    plt.grid(True, alpha=0.3)
    plt.axis('equal')
    
    if save_path:
        plt.savefig(save_path, dpi=300, bbox_inches='tight')
    
    if show:
        plt.show()
    else:
        plt.close()


def plot_feature_tracking(feature_history, title="Feature Tracking Statistics", 
                         save_path=None, show=True):
    """
    Plot feature tracking statistics.
    
    Args:
        feature_history: List of feature tracking results
        title: Plot title
        save_path: Path to save figure
        show: Whether to show the plot
    """
    if not feature_history:
        print("No feature history available")
        return
    
    # Extract statistics
    num_features = [len(fh['points_3d']) for fh in feature_history]
    reprojection_errors = [fh['reprojection_error'] for fh in feature_history]
    
    # Plot
    fig, axes = plt.subplots(2, 1, figsize=(12, 8))
    
    time_steps = np.arange(len(num_features))
    
    # Number of features
    axes[0].plot(time_steps, num_features, 'b-', linewidth=2)
    axes[0].set_ylabel('Number of Features')
    axes[0].set_title('Feature Count Over Time')
    axes[0].grid(True, alpha=0.3)
    
    # Reprojection error
    axes[1].plot(time_steps, reprojection_errors, 'r-', linewidth=2)
    axes[1].set_ylabel('Reprojection Error (pixels)')
    axes[1].set_xlabel('Time Step')
    axes[1].set_title('Reprojection Error Over Time')
    axes[1].grid(True, alpha=0.3)
    
    plt.suptitle(title)
    plt.tight_layout()
    
    if save_path:
        plt.savefig(save_path, dpi=300, bbox_inches='tight')
    
    if show:
        plt.show()
    else:
        plt.close()


def plot_error_comparison(estimated_trajectory, ground_truth_trajectory, 
                         estimated_orientations, ground_truth_orientations,
                         title="Error Analysis", save_path=None, show=True):
    """
    Plot error comparison between estimated and ground truth.
    
    Args:
        estimated_trajectory: Estimated trajectory
        ground_truth_trajectory: Ground truth trajectory
        estimated_orientations: Estimated orientations
        ground_truth_orientations: Ground truth orientations
        title: Plot title
        save_path: Path to save figure
        show: Whether to show the plot
    """
    # Compute errors
    est_positions = np.array([pose[0] for pose in estimated_trajectory])
    gt_positions = np.array(ground_truth_trajectory)
    
    # Ensure same length
    min_len = min(len(est_positions), len(gt_positions))
    est_positions = est_positions[:min_len]
    gt_positions = gt_positions[:min_len]
    
    # Position errors
    position_errors = np.linalg.norm(est_positions - gt_positions, axis=1)
    
    # Orientation errors
    orientation_errors = []
    est_quats = np.array([pose[1] for pose in estimated_trajectory])[:min_len]
    gt_quats = np.array(ground_truth_orientations)[:min_len]
    
    for q_est, q_gt in zip(est_quats, gt_quats):
        q_error = quaternion_multiply(q_est, quaternion_conjugate(q_gt))
        angle_error = 2 * np.arccos(np.clip(abs(q_error[0]), 0, 1))
        orientation_errors.append(np.degrees(angle_error))
    
    orientation_errors = np.array(orientation_errors)
    
    # Plot
    fig, axes = plt.subplots(2, 1, figsize=(12, 8))
    
    time_steps = np.arange(len(position_errors))
    
    # Position error
    axes[0].plot(time_steps, position_errors, 'b-', linewidth=2)
    axes[0].set_ylabel('Position Error (m)')
    axes[0].set_title('Position Error Over Time')
    axes[0].grid(True, alpha=0.3)
    axes[0].axhline(y=np.mean(position_errors), color='r', linestyle='--', 
                   label=f'Mean: {np.mean(position_errors):.3f} m')
    axes[0].legend()
    
    # Orientation error
    axes[1].plot(time_steps, orientation_errors, 'g-', linewidth=2)
    axes[1].set_ylabel('Orientation Error (deg)')
    axes[1].set_xlabel('Time Step')
    axes[1].set_title('Orientation Error Over Time')
    axes[1].grid(True, alpha=0.3)
    axes[1].axhline(y=np.mean(orientation_errors), color='r', linestyle='--',
                   label=f'Mean: {np.mean(orientation_errors):.3f} deg')
    axes[1].legend()
    
    plt.suptitle(title)
    plt.tight_layout()
    
    if save_path:
        plt.savefig(save_path, dpi=300, bbox_inches='tight')
    
    if show:
        plt.show()
    else:
        plt.close()


def create_summary_plot(ekf_slam, ground_truth_trajectory=None, ground_truth_orientations=None,
                       save_path=None, show=True):
    """
    Create a comprehensive summary plot of SLAM results.
    
    Args:
        ekf_slam: EKF-SLAM instance
        ground_truth_trajectory: Ground truth trajectory (optional)
        ground_truth_orientations: Ground truth orientations (optional)
        save_path: Path to save figure
        show: Whether to show the plot
    """
    trajectory = ekf_slam.get_trajectory()
    feature_history = ekf_slam.get_feature_history()
    
    # Create subplots
    fig = plt.figure(figsize=(20, 12))
    
    # 3D trajectory
    ax1 = fig.add_subplot(2, 3, 1, projection='3d')
    positions = np.array([pose[0] for pose in trajectory])
    ax1.plot(positions[:, 0], positions[:, 1], positions[:, 2], 'b-', linewidth=2)
    if ground_truth_trajectory is not None:
        gt_positions = np.array(ground_truth_trajectory)
        ax1.plot(gt_positions[:, 0], gt_positions[:, 1], gt_positions[:, 2], 
                'r--', linewidth=2, label='Ground Truth')
    ax1.set_title('3D Trajectory')
    ax1.set_xlabel('X (m)')
    ax1.set_ylabel('Y (m)')
    ax1.set_zlabel('Z (m)')
    
    # 2D trajectory
    ax2 = fig.add_subplot(2, 3, 2)
    ax2.plot(positions[:, 0], positions[:, 1], 'b-', linewidth=2)
    if ground_truth_trajectory is not None:
        ax2.plot(gt_positions[:, 0], gt_positions[:, 1], 'r--', linewidth=2)
    ax2.set_title('2D Trajectory (Top View)')
    ax2.set_xlabel('X (m)')
    ax2.set_ylabel('Y (m)')
    ax2.grid(True, alpha=0.3)
    ax2.axis('equal')
    
    # Orientation
    ax3 = fig.add_subplot(2, 3, 3)
    euler_angles = []
    for pose in trajectory:
        q = pose[1]
        R = quaternion_to_rotation_matrix(q)
        euler = rotation_matrix_to_euler(R)
        euler_angles.append(euler)
    euler_angles = np.array(euler_angles)
    time_steps = np.arange(len(euler_angles))
    ax3.plot(time_steps, np.degrees(euler_angles[:, 2]), 'g-', linewidth=2)
    ax3.set_title('Yaw Angle')
    ax3.set_xlabel('Time Step')
    ax3.set_ylabel('Yaw (deg)')
    ax3.grid(True, alpha=0.3)
    
    # Feature count
    ax4 = fig.add_subplot(2, 3, 4)
    if feature_history:
        num_features = [len(fh['points_3d']) for fh in feature_history]
        ax4.plot(num_features, 'b-', linewidth=2)
        ax4.set_title('Number of Tracked Features')
        ax4.set_xlabel('Time Step')
        ax4.set_ylabel('Feature Count')
        ax4.grid(True, alpha=0.3)
    
    # Reprojection error
    ax5 = fig.add_subplot(2, 3, 5)
    if feature_history:
        reprojection_errors = [fh['reprojection_error'] for fh in feature_history]
        ax5.plot(reprojection_errors, 'r-', linewidth=2)
        ax5.set_title('Reprojection Error')
        ax5.set_xlabel('Time Step')
        ax5.set_ylabel('Error (pixels)')
        ax5.grid(True, alpha=0.3)
    
    # Error comparison
    ax6 = fig.add_subplot(2, 3, 6)
    if ground_truth_trajectory is not None:
        est_positions = np.array([pose[0] for pose in trajectory])
        gt_positions = np.array(ground_truth_trajectory)
        min_len = min(len(est_positions), len(gt_positions))
        position_errors = np.linalg.norm(est_positions[:min_len] - gt_positions[:min_len], axis=1)
        ax6.plot(position_errors, 'b-', linewidth=2)
        ax6.set_title('Position Error')
        ax6.set_xlabel('Time Step')
        ax6.set_ylabel('Error (m)')
        ax6.grid(True, alpha=0.3)
    
    plt.tight_layout()
    
    if save_path:
        plt.savefig(save_path, dpi=300, bbox_inches='tight')
    
    if show:
        plt.show()
    else:
        plt.close()
