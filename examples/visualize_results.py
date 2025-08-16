"""
Visualization example for SLAM results.
Loads and displays results from the SLAM simulation.
"""

import numpy as np
import matplotlib.pyplot as plt
import pickle
import os

# Add src to path
import sys
sys.path.append(os.path.join(os.path.dirname(__file__), '..', 'src'))

from utils.visualization import *


def load_results(filepath='data/slam_results.pkl'):
    """Load SLAM results from file."""
    if not os.path.exists(filepath):
        print(f"Results file not found: {filepath}")
        print("Please run the simulation first using examples/run_simulation.py")
        return None
    
    with open(filepath, 'rb') as f:
        results = pickle.load(f)
    
    return results


def visualize_trajectory():
    """Visualize the SLAM trajectory."""
    print("=== SLAM Trajectory Visualization ===")
    
    # Load results
    results = load_results()
    if results is None:
        return
    
    trajectory = results['trajectory']
    
    print(f"Trajectory length: {len(trajectory)} poses")
    
    # Create visualizations
    print("Creating trajectory visualizations...")
    
    # 3D trajectory
    plot_trajectory_3d(
        trajectory,
        title="Visual-Inertial SLAM Trajectory",
        save_path="data/trajectory_3d_viz.png"
    )
    
    # 2D trajectory
    plot_trajectory_2d(
        trajectory,
        title="SLAM Trajectory (Top View)",
        save_path="data/trajectory_2d_viz.png"
    )
    
    # Orientation
    plot_orientation_euler(
        trajectory,
        title="Orientation (Euler Angles)",
        save_path="data/orientation_viz.png"
    )
    
    print("Trajectory visualizations completed!")


def visualize_feature_tracking():
    """Visualize feature tracking statistics."""
    print("=== Feature Tracking Visualization ===")
    
    # Load results
    results = load_results()
    if results is None:
        return
    
    feature_history = results['feature_history']
    
    if not feature_history:
        print("No feature tracking data available")
        return
    
    print(f"Feature tracking history: {len(feature_history)} updates")
    
    # Create visualization
    plot_feature_tracking(
        feature_history,
        title="Feature Tracking Statistics",
        save_path="data/feature_tracking_viz.png"
    )
    
    print("Feature tracking visualization completed!")


def visualize_performance():
    """Visualize performance metrics."""
    print("=== Performance Visualization ===")
    
    # Load results
    results = load_results()
    if results is None:
        return
    
    # Extract performance metrics
    processing_time = results['processing_time']
    camera_updates = results['camera_updates']
    total_camera_measurements = results['total_camera_measurements']
    
    # Create performance summary
    fig, axes = plt.subplots(2, 2, figsize=(12, 8))
    
    # Processing time
    axes[0, 0].bar(['Processing Time'], [processing_time], color='blue')
    axes[0, 0].set_ylabel('Time (seconds)')
    axes[0, 0].set_title('Total Processing Time')
    axes[0, 0].grid(True, alpha=0.3)
    
    # Camera update success rate
    success_rate = camera_updates / total_camera_measurements * 100
    axes[0, 1].bar(['Success Rate'], [success_rate], color='green')
    axes[0, 1].set_ylabel('Success Rate (%)')
    axes[0, 1].set_title('Camera Update Success Rate')
    axes[0, 1].grid(True, alpha=0.3)
    
    # Camera measurements
    axes[1, 0].bar(['Total', 'Successful'], [total_camera_measurements, camera_updates], 
                   color=['red', 'green'])
    axes[1, 0].set_ylabel('Count')
    axes[1, 0].set_title('Camera Measurements')
    axes[1, 0].grid(True, alpha=0.3)
    
    # Average processing time per measurement
    avg_time = processing_time / total_camera_measurements * 1000  # ms
    axes[1, 1].bar(['Avg Time'], [avg_time], color='orange')
    axes[1, 1].set_ylabel('Time (ms)')
    axes[1, 1].set_title('Average Processing Time per Measurement')
    axes[1, 1].grid(True, alpha=0.3)
    
    plt.tight_layout()
    plt.savefig('data/performance_metrics.png', dpi=300, bbox_inches='tight')
    plt.show()
    
    # Print statistics
    print(f"Total processing time: {processing_time:.2f} s")
    print(f"Camera update success rate: {success_rate:.1f}%")
    print(f"Total camera measurements: {total_camera_measurements}")
    print(f"Successful camera updates: {camera_updates}")
    print(f"Average processing time per measurement: {avg_time:.2f} ms")
    
    if 'position_error' in results:
        print(f"Position error: {results['position_error']:.3f} m")
    
    if 'orientation_error' in results:
        print(f"Orientation error: {results['orientation_error']:.3f} degrees")
    
    print("Performance visualization completed!")


def create_comprehensive_report():
    """Create a comprehensive report of all results."""
    print("=== Comprehensive SLAM Report ===")
    
    # Load results
    results = load_results()
    if results is None:
        return
    
    # Create comprehensive visualization
    trajectory = results['trajectory']
    feature_history = results['feature_history']
    
    # Create subplots
    fig = plt.figure(figsize=(20, 16))
    
    # 3D trajectory
    ax1 = fig.add_subplot(3, 3, 1, projection='3d')
    positions = np.array([pose[0] for pose in trajectory])
    ax1.plot(positions[:, 0], positions[:, 1], positions[:, 2], 'b-', linewidth=2)
    ax1.set_title('3D Trajectory')
    ax1.set_xlabel('X (m)')
    ax1.set_ylabel('Y (m)')
    ax1.set_zlabel('Z (m)')
    
    # 2D trajectory
    ax2 = fig.add_subplot(3, 3, 2)
    ax2.plot(positions[:, 0], positions[:, 1], 'b-', linewidth=2)
    ax2.set_title('2D Trajectory (Top View)')
    ax2.set_xlabel('X (m)')
    ax2.set_ylabel('Y (m)')
    ax2.grid(True, alpha=0.3)
    ax2.axis('equal')
    
    # Orientation
    ax3 = fig.add_subplot(3, 3, 3)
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
    ax4 = fig.add_subplot(3, 3, 4)
    if feature_history:
        num_features = [len(fh['points_3d']) for fh in feature_history]
        ax4.plot(num_features, 'b-', linewidth=2)
        ax4.set_title('Number of Tracked Features')
        ax4.set_xlabel('Time Step')
        ax4.set_ylabel('Feature Count')
        ax4.grid(True, alpha=0.3)
    
    # Reprojection error
    ax5 = fig.add_subplot(3, 3, 5)
    if feature_history:
        reprojection_errors = [fh['reprojection_error'] for fh in feature_history]
        ax5.plot(reprojection_errors, 'r-', linewidth=2)
        ax5.set_title('Reprojection Error')
        ax5.set_xlabel('Time Step')
        ax5.set_ylabel('Error (pixels)')
        ax5.grid(True, alpha=0.3)
    
    # Performance metrics
    ax6 = fig.add_subplot(3, 3, 6)
    processing_time = results['processing_time']
    camera_updates = results['camera_updates']
    total_camera_measurements = results['total_camera_measurements']
    success_rate = camera_updates / total_camera_measurements * 100
    
    metrics = ['Processing\nTime (s)', 'Success\nRate (%)', 'Camera\nUpdates']
    values = [processing_time, success_rate, camera_updates]
    colors = ['blue', 'green', 'orange']
    
    bars = ax6.bar(metrics, values, color=colors)
    ax6.set_title('Performance Metrics')
    ax6.grid(True, alpha=0.3)
    
    # Add value labels on bars
    for bar, value in zip(bars, values):
        height = bar.get_height()
        ax6.text(bar.get_x() + bar.get_width()/2., height + 0.01,
                f'{value:.1f}', ha='center', va='bottom')
    
    # Trajectory statistics
    ax7 = fig.add_subplot(3, 3, 7)
    trajectory_length = np.sum(np.linalg.norm(np.diff(positions, axis=0), axis=1))
    max_distance = np.max(np.linalg.norm(positions, axis=1))
    avg_speed = trajectory_length / results['processing_time']
    
    stats = ['Trajectory\nLength (m)', 'Max\nDistance (m)', 'Avg\nSpeed (m/s)']
    stat_values = [trajectory_length, max_distance, avg_speed]
    stat_colors = ['purple', 'brown', 'pink']
    
    stat_bars = ax7.bar(stats, stat_values, color=stat_colors)
    ax7.set_title('Trajectory Statistics')
    ax7.grid(True, alpha=0.3)
    
    # Add value labels on bars
    for bar, value in zip(stat_bars, stat_values):
        height = bar.get_height()
        ax7.text(bar.get_x() + bar.get_width()/2., height + 0.01,
                f'{value:.2f}', ha='center', va='bottom')
    
    # Error analysis (if available)
    ax8 = fig.add_subplot(3, 3, 8)
    if 'position_error' in results and 'orientation_error' in results:
        errors = ['Position\nError (m)', 'Orientation\nError (deg)']
        error_values = [results['position_error'], results['orientation_error']]
        error_colors = ['red', 'darkred']
        
        error_bars = ax8.bar(errors, error_values, color=error_colors)
        ax8.set_title('Error Analysis')
        ax8.grid(True, alpha=0.3)
        
        # Add value labels on bars
        for bar, value in zip(error_bars, error_values):
            height = bar.get_height()
            ax8.text(bar.get_x() + bar.get_width()/2., height + 0.001,
                    f'{value:.3f}', ha='center', va='bottom')
    else:
        ax8.text(0.5, 0.5, 'No ground truth\navailable for\nerror analysis', 
                ha='center', va='center', transform=ax8.transAxes)
        ax8.set_title('Error Analysis')
    
    # Summary text
    ax9 = fig.add_subplot(3, 3, 9)
    ax9.axis('off')
    
    summary_text = f"""
    SLAM Simulation Summary
    
    Trajectory:
    • Length: {len(trajectory)} poses
    • Duration: {results['processing_time']:.2f} s
    • Success Rate: {success_rate:.1f}%
    
    Performance:
    • Processing Time: {processing_time:.2f} s
    • Camera Updates: {camera_updates}/{total_camera_measurements}
    • Avg Time/Measurement: {processing_time/total_camera_measurements*1000:.2f} ms
    
    Features:
    • Tracking History: {len(feature_history)} updates
    • Avg Features: {np.mean([len(fh['points_3d']) for fh in feature_history]):.1f}
    """
    
    if 'position_error' in results:
        summary_text += f"\nErrors:\n• Position: {results['position_error']:.3f} m\n• Orientation: {results['orientation_error']:.3f}°"
    
    ax9.text(0.05, 0.95, summary_text, transform=ax9.transAxes, 
             fontsize=10, verticalalignment='top', fontfamily='monospace')
    
    plt.tight_layout()
    plt.savefig('data/comprehensive_report.png', dpi=300, bbox_inches='tight')
    plt.show()
    
    print("Comprehensive report created and saved to data/comprehensive_report.png")


def main():
    """Main function to run all visualizations."""
    print("Visual-Inertial SLAM Results Visualization")
    print("=" * 50)
    
    # Check if results exist
    if not os.path.exists('data/slam_results.pkl'):
        print("No SLAM results found!")
        print("Please run the simulation first using:")
        print("python examples/run_simulation.py")
        return
    
    # Run different visualizations
    while True:
        print("\nChoose visualization option:")
        print("1. Trajectory visualization")
        print("2. Feature tracking visualization")
        print("3. Performance metrics")
        print("4. Comprehensive report")
        print("5. All visualizations")
        print("6. Exit")
        
        choice = input("\nEnter your choice (1-6): ").strip()
        
        if choice == '1':
            visualize_trajectory()
        elif choice == '2':
            visualize_feature_tracking()
        elif choice == '3':
            visualize_performance()
        elif choice == '4':
            create_comprehensive_report()
        elif choice == '5':
            print("\nRunning all visualizations...")
            visualize_trajectory()
            visualize_feature_tracking()
            visualize_performance()
            create_comprehensive_report()
            print("\nAll visualizations completed!")
        elif choice == '6':
            print("Exiting...")
            break
        else:
            print("Invalid choice. Please enter a number between 1 and 6.")


if __name__ == "__main__":
    main()
