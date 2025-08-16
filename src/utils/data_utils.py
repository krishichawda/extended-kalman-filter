"""
Data utilities for loading and processing sensor data.
"""

import numpy as np
import cv2
import os
import pickle
from typing import List, Tuple, Dict, Optional


def load_camera_calibration(calibration_file: str) -> Tuple[np.ndarray, float]:
    """
    Load camera calibration from file.
    
    Args:
        calibration_file: Path to calibration file
        
    Returns:
        camera_matrix: 3x3 camera intrinsic matrix
        baseline: Stereo camera baseline
    """
    if not os.path.exists(calibration_file):
        raise FileNotFoundError(f"Calibration file not found: {calibration_file}")
    
    # Default calibration (can be extended to load from various formats)
    camera_matrix = np.array([
        [525.0, 0, 320.0],
        [0, 525.0, 240.0],
        [0, 0, 1]
    ])
    baseline = 0.12
    
    return camera_matrix, baseline


def load_imu_data(imu_file: str) -> List[Tuple[float, np.ndarray, np.ndarray]]:
    """
    Load IMU data from file.
    
    Args:
        imu_file: Path to IMU data file
        
    Returns:
        imu_data: List of (timestamp, accelerometer, gyroscope) tuples
    """
    if not os.path.exists(imu_file):
        raise FileNotFoundError(f"IMU file not found: {imu_file}")
    
    # This is a placeholder - implement based on your data format
    # Example: CSV, ROS bag, etc.
    imu_data = []
    
    try:
        # Try to load as pickle first
        with open(imu_file, 'rb') as f:
            imu_data = pickle.load(f)
    except:
        # Try to load as CSV
        try:
            data = np.loadtxt(imu_file, delimiter=',')
            for row in data:
                timestamp = row[0]
                acc = row[1:4]
                gyro = row[4:7]
                imu_data.append((timestamp, acc, gyro))
        except:
            raise ValueError(f"Could not load IMU data from {imu_file}")
    
    return imu_data


def load_stereo_images(left_dir: str, right_dir: str, 
                      start_idx: int = 0, end_idx: Optional[int] = None) -> List[Tuple[float, np.ndarray, np.ndarray]]:
    """
    Load stereo images from directories.
    
    Args:
        left_dir: Directory containing left camera images
        right_dir: Directory containing right camera images
        start_idx: Starting image index
        end_idx: Ending image index (optional)
        
    Returns:
        camera_data: List of (timestamp, left_image, right_image) tuples
    """
    if not os.path.exists(left_dir):
        raise FileNotFoundError(f"Left image directory not found: {left_dir}")
    
    if not os.path.exists(right_dir):
        raise FileNotFoundError(f"Right image directory not found: {right_dir}")
    
    # Get image files
    left_files = sorted([f for f in os.listdir(left_dir) if f.endswith(('.png', '.jpg', '.jpeg'))])
    right_files = sorted([f for f in os.listdir(right_dir) if f.endswith(('.png', '.jpg', '.jpeg'))])
    
    if len(left_files) != len(right_files):
        raise ValueError("Number of left and right images must be equal")
    
    # Limit range if specified
    if end_idx is None:
        end_idx = len(left_files)
    
    left_files = left_files[start_idx:end_idx]
    right_files = right_files[start_idx:end_idx]
    
    camera_data = []
    
    for i, (left_file, right_file) in enumerate(zip(left_files, right_files)):
        # Load images
        left_path = os.path.join(left_dir, left_file)
        right_path = os.path.join(right_dir, right_file)
        
        left_image = cv2.imread(left_path, cv2.IMREAD_GRAYSCALE)
        right_image = cv2.imread(right_path, cv2.IMREAD_GRAYSCALE)
        
        if left_image is None or right_image is None:
            print(f"Warning: Could not load images {left_path} or {right_path}")
            continue
        
        # Use index as timestamp (can be modified based on your data)
        timestamp = float(start_idx + i) * 0.1  # Assuming 10 Hz
        
        camera_data.append((timestamp, left_image, right_image))
    
    return camera_data


def synchronize_data(imu_data: List[Tuple[float, np.ndarray, np.ndarray]], 
                    camera_data: List[Tuple[float, np.ndarray, np.ndarray]],
                    max_time_diff: float = 0.05) -> Tuple[List, List]:
    """
    Synchronize IMU and camera data based on timestamps.
    
    Args:
        imu_data: List of (timestamp, acc, gyro) tuples
        camera_data: List of (timestamp, left_image, right_image) tuples
        max_time_diff: Maximum allowed time difference for synchronization
        
    Returns:
        synchronized_imu: Synchronized IMU data
        synchronized_camera: Synchronized camera data
    """
    synchronized_imu = []
    synchronized_camera = []
    
    for cam_timestamp, left_img, right_img in camera_data:
        # Find closest IMU measurement
        closest_imu = None
        min_time_diff = float('inf')
        
        for imu_timestamp, acc, gyro in imu_data:
            time_diff = abs(cam_timestamp - imu_timestamp)
            if time_diff < min_time_diff:
                min_time_diff = time_diff
                closest_imu = (imu_timestamp, acc, gyro)
        
        # Check if time difference is acceptable
        if closest_imu is not None and min_time_diff <= max_time_diff:
            synchronized_imu.append(closest_imu)
            synchronized_camera.append((cam_timestamp, left_img, right_img))
    
    return synchronized_imu, synchronized_camera


def save_results(results: Dict, filepath: str):
    """
    Save SLAM results to file.
    
    Args:
        results: Dictionary containing results
        filepath: Path to save file
    """
    os.makedirs(os.path.dirname(filepath), exist_ok=True)
    
    with open(filepath, 'wb') as f:
        pickle.dump(results, f)


def load_results(filepath: str) -> Dict:
    """
    Load SLAM results from file.
    
    Args:
        filepath: Path to results file
        
    Returns:
        results: Dictionary containing results
    """
    if not os.path.exists(filepath):
        raise FileNotFoundError(f"Results file not found: {filepath}")
    
    with open(filepath, 'rb') as f:
        results = pickle.load(f)
    
    return results


def create_dataset_summary(dataset: Dict) -> str:
    """
    Create a summary of the dataset.
    
    Args:
        dataset: Dataset dictionary
        
    Returns:
        summary: String summary of the dataset
    """
    summary = "Dataset Summary:\n"
    summary += "=" * 50 + "\n"
    
    if 'imu_data' in dataset:
        summary += f"IMU measurements: {len(dataset['imu_data'])}\n"
    
    if 'camera_data' in dataset:
        summary += f"Camera measurements: {len(dataset['camera_data'])}\n"
    
    if 'ground_truth' in dataset:
        summary += f"Ground truth poses: {len(dataset['ground_truth']['positions'])}\n"
    
    if 'trajectory' in dataset:
        summary += f"Trajectory length: {len(dataset['trajectory'])} poses\n"
    
    if 'features_3d' in dataset:
        summary += f"3D features: {len(dataset['features_3d'])}\n"
    
    # Time range
    if 'imu_data' in dataset and dataset['imu_data']:
        imu_timestamps = [data[0] for data in dataset['imu_data']]
        summary += f"Time range: {min(imu_timestamps):.2f}s - {max(imu_timestamps):.2f}s\n"
        summary += f"Duration: {max(imu_timestamps) - min(imu_timestamps):.2f}s\n"
    
    return summary


def validate_data(dataset: Dict) -> bool:
    """
    Validate dataset integrity.
    
    Args:
        dataset: Dataset dictionary
        
    Returns:
        is_valid: Whether dataset is valid
    """
    try:
        # Check required keys
        required_keys = ['imu_data', 'camera_data']
        for key in required_keys:
            if key not in dataset:
                print(f"Missing required key: {key}")
                return False
        
        # Check data types
        if not isinstance(dataset['imu_data'], list):
            print("IMU data must be a list")
            return False
        
        if not isinstance(dataset['camera_data'], list):
            print("Camera data must be a list")
            return False
        
        # Check data structure
        for i, (timestamp, acc, gyro) in enumerate(dataset['imu_data']):
            if not isinstance(timestamp, (int, float)):
                print(f"Invalid timestamp type at index {i}")
                return False
            
            if not isinstance(acc, np.ndarray) or acc.shape != (3,):
                print(f"Invalid accelerometer data at index {i}")
                return False
            
            if not isinstance(gyro, np.ndarray) or gyro.shape != (3,):
                print(f"Invalid gyroscope data at index {i}")
                return False
        
        for i, (timestamp, left_img, right_img) in enumerate(dataset['camera_data']):
            if not isinstance(timestamp, (int, float)):
                print(f"Invalid timestamp type at index {i}")
                return False
            
            if not isinstance(left_img, np.ndarray) or left_img.ndim != 2:
                print(f"Invalid left image at index {i}")
                return False
            
            if not isinstance(right_img, np.ndarray) or right_img.ndim != 2:
                print(f"Invalid right image at index {i}")
                return False
        
        print("Dataset validation passed!")
        return True
        
    except Exception as e:
        print(f"Dataset validation failed: {e}")
        return False
