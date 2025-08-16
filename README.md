# Extended Kalman Filter for Visual-Inertial SLAM

This project implements a Visual-Inertial SLAM system using an Extended Kalman Filter (EKF) that combines synchronized measurements from an IMU and stereo camera for simultaneous localization and mapping.

## Features

- **Extended Kalman Filter** with SE(3) kinematics for state estimation
- **IMU prediction model** using accelerometer and gyroscope data
- **Stereo camera observation model** for feature-based updates
- **Data synchronization** between IMU and camera measurements
- **3D visualization** of trajectory and map points
- **Simulation environment** for testing and validation

## Project Structure

```
kalman_filter/
├── src/
│   ├── ekf/                    # Core EKF implementation
│   │   ├── __init__.py
│   │   ├── ekf_slam.py         # Main EKF-SLAM class
│   │   ├── state_model.py      # State representation and kinematics
│   │   └── measurement_model.py # IMU and camera models
│   ├── utils/
│   │   ├── __init__.py
│   │   ├── geometry.py         # Geometric utilities
│   │   ├── visualization.py    # Plotting and visualization
│   │   └── data_utils.py       # Data processing utilities
│   └── simulation/
│       ├── __init__.py
│       ├── simulator.py        # Simulation environment
│       └── data_generator.py   # Synthetic data generation
├── examples/
│   ├── run_simulation.py       # Main simulation example
│   └── visualize_results.py    # Results visualization
├── tests/
│   └── test_ekf.py            # Unit tests
└── data/                      # Data storage
```

## Installation

1. Clone the repository
2. Install dependencies:
```bash
pip install -r requirements.txt
```

## Usage

### Running the Simulation

```python
from examples.run_simulation import main
main()
```

### Visualizing Results

```python
from examples.visualize_results import visualize_trajectory
visualize_trajectory()
```

## Mathematical Background

### State Representation
The system state is represented in SE(3) as:
- Position: p ∈ ℝ³
- Orientation: R ∈ SO(3) (rotation matrix)
- Velocity: v ∈ ℝ³
- IMU biases: b_a, b_g ∈ ℝ³

### Prediction Step
Based on IMU measurements (accelerometer and gyroscope):
- Propagate state using SE(3) kinematics
- Update covariance matrix

### Update Step
Based on stereo camera observations:
- Feature detection and matching
- Triangulation for 3D points
- EKF update using reprojection error

## Key Components

1. **EKF-SLAM Class**: Main filter implementation
2. **State Model**: SE(3) kinematics and state propagation
3. **Measurement Models**: IMU and stereo camera models
4. **Data Synchronization**: Time alignment of sensor data
5. **Visualization**: 3D trajectory and map visualization

## Performance Metrics

The system provides:
- Position and orientation accuracy
- Feature tracking statistics
- Computational performance metrics
- Visualization of trajectory and map points

## License

MIT License
