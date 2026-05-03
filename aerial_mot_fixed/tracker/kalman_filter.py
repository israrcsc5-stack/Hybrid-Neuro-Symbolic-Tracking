"""
Kalman Filter for Oriented Bounding Boxes
Provides motion prediction for tracked objects in the aerial MOT system.
"""

import numpy as np
from typing import Tuple, Optional
from filterpy.kalman import KalmanFilter


class KalmanFilterOBB:
    """
    Kalman Filter for tracking oriented bounding boxes.
    
    This class implements a Kalman filter specifically designed for tracking
    objects represented by oriented bounding boxes (OBB). The state vector
    includes both position/size parameters and their velocities, enabling
    prediction of object motion during occlusions. The filter handles the
    5-parameter OBB representation: center x, center y, width, height, angle.
    
    The Kalman filter operates in two phases:
    
    Prediction phase: Based on the motion model, the filter predicts where
    the object will be in the next frame. This uses the current velocity
    estimate to extrapolate the position. The prediction step also increases
    the uncertainty in the state estimate, reflecting our decreased confidence
    when we haven't observed the object. For aerial vehicle tracking, a
    constant velocity model works well since vehicles typically move smoothly
    without sudden direction changes visible at the frame rate.
    
    Update phase: When a new detection is available, the filter combines
    the predicted state with the observed measurement. This combination is
    weighted by the uncertainties of both the prediction and the measurement,
    producing an optimal state estimate in the minimum mean square error sense.
    The update step reduces uncertainty, as we gain information from the
    observation.
    
    The filter uses these state variables:
    - x[0]: cx - center x position
    - x[1]: cy - center y position  
    - x[2]: w - width
    - x[3]: h - height
    - x[4]: angle - rotation angle
    - x[5]: vx - velocity in x direction
    - x[6]: vy - velocity in y direction
    - x[7]: va - angular velocity (rotation rate)
    
    The measurement vector is the 5-parameter OBB: [cx, cy, w, h, angle]
    
    Args:
        initial_bbox: Initial bounding box (cx, cy, w, h, angle)
        process_noise_scale: Multiplier for process noise covariance
        measurement_noise_scale: Multiplier for measurement noise covariance
    
    Example:
        >>> kf = KalmanFilterOBB((500, 300, 50, 30, 0.1))
        >>> predicted_bbox = kf.predict()  # Get predicted position
        >>> kf.update(measured_bbox)  # Correct with new measurement
    """
    
    def __init__(
        self,
        initial_bbox: Tuple[float, float, float, float, float],
        process_noise_scale: float = 1.0,
        measurement_noise_scale: float = 1.0,
    ):
        # State dimension: [cx, cy, w, h, angle, vx, vy, va]
        # Measurement dimension: [cx, cy, w, h, angle]
        self.dim_x = 8
        self.dim_z = 5
        
        # Initialize filter
        self.kf = KalmanFilter(dim_x=self.dim_x, dim_z=self.dim_z)
        
        # Initialize state with initial bbox and zero velocities
        cx, cy, w, h, angle = initial_bbox
        self.kf.x = np.array([cx, cy, w, h, angle, 0, 0, 0], dtype=float).reshape(-1, 1)
        
        # State transition matrix (constant velocity model)
        # Position is updated by velocity: x_new = x + v * dt (dt = 1 frame)
        self.kf.F = np.array([
            [1, 0, 0, 0, 0, 1, 0, 0],  # cx -> cx + vx
            [0, 1, 0, 0, 0, 0, 1, 0],  # cy -> cy + vy
            [0, 0, 1, 0, 0, 0, 0, 0],  # w (constant)
            [0, 0, 0, 1, 0, 0, 0, 0],  # h (constant)
            [0, 0, 0, 0, 1, 0, 0, 1],  # angle -> angle + va
            [0, 0, 0, 0, 0, 1, 0, 0],  # vx (constant velocity)
            [0, 0, 0, 0, 0, 0, 1, 0],  # vy (constant velocity)
            [0, 0, 0, 0, 0, 0, 0, 1],  # va (constant angular velocity)
        ], dtype=float)
        
        # Measurement matrix: we observe cx, cy, w, h, angle directly
        self.kf.H = np.array([
            [1, 0, 0, 0, 0, 0, 0, 0],
            [0, 1, 0, 0, 0, 0, 0, 0],
            [0, 0, 1, 0, 0, 0, 0, 0],
            [0, 0, 0, 1, 0, 0, 0, 0],
            [0, 0, 0, 0, 1, 0, 0, 0],
        ], dtype=float)
        
        # Measurement noise covariance R
        # Lower values mean we trust measurements more
        # Position measurement noise (pixels^2)
        pos_std = 5.0 * measurement_noise_scale
        # Size measurement noise
        size_std = 10.0 * measurement_noise_scale
        # Angle measurement noise (radians^2)
        angle_std = 0.1 * measurement_noise_scale
        
        self.kf.R = np.diag([
            pos_std**2,    # cx variance
            pos_std**2,    # cy variance
            size_std**2,   # w variance
            size_std**2,   # h variance
            angle_std**2,  # angle variance
        ])
        
        # Process noise covariance Q
        # Higher values mean we expect more motion between frames
        # This should reflect the expected variability in vehicle motion
        pos_process_std = 10.0 * process_noise_scale
        size_process_std = 2.0 * process_noise_scale
        angle_process_std = 0.05 * process_noise_scale
        vel_process_std = 5.0 * process_noise_scale
        ang_vel_process_std = 0.02 * process_noise_scale
        
        self.kf.Q = np.diag([
            pos_process_std**2,      # cx process noise
            pos_process_std**2,      # cy process noise
            size_process_std**2,     # w process noise
            size_process_std**2,     # h process noise
            angle_process_std**2,    # angle process noise
            vel_process_std**2,      # vx process noise
            vel_process_std**2,      # vy process noise
            ang_vel_process_std**2,  # va process noise
        ])
        
        # Initial state covariance P
        # Higher values mean we're uncertain about initial state
        # This gets refined as we observe the track
        self.kf.P = np.diag([
            100,   # cx uncertainty
            100,   # cy uncertainty
            100,   # w uncertainty
            100,   # h uncertainty
            1,     # angle uncertainty
            1000,  # vx uncertainty (high since we don't know initial velocity)
            1000,  # vy uncertainty
            10,    # va uncertainty
        ])
    
    def predict(self) -> np.ndarray:
        """
        Perform the prediction step of the Kalman filter.
        
        The prediction step advances the state estimate forward in time using
        the motion model defined by the state transition matrix F. For our
        constant velocity model, this means adding the velocity to the position.
        The prediction step also updates the covariance matrix P to reflect
        increased uncertainty due to process noise.
        
        After prediction, the filter's state x contains our best estimate of
        where the object will be, given no new observations. This is crucial
        for maintaining tracking through occlusions where detections are missing.
        
        Returns:
            Predicted bounding box as numpy array (cx, cy, w, h, angle)
        """
        self.kf.predict()
        
        # Extract bbox from state and return as 1D array
        bbox = self.kf.x[:5].flatten()
        
        # Normalize angle to [-pi, pi]
        bbox[4] = self._normalize_angle(bbox[4])
        
        return bbox
    
    def update(self, measurement: np.ndarray) -> np.ndarray:
        """
        Perform the update step of the Kalman filter.
        
        The update (or correction) step incorporates a new measurement into the
        state estimate. The Kalman gain determines how much weight to give to
        the measurement versus the prediction, based on their respective
        uncertainties. If we're very uncertain about our prediction (large P)
        but confident in the measurement (small R), we'll weight the measurement
        heavily. If the opposite is true, we'll trust the prediction more.
        
        The update step reduces the state covariance P, reflecting our increased
        confidence in the state estimate after observing the measurement. Over
        time, as we accumulate more observations, the filter converges to an
        accurate estimate of both position and velocity.
        
        Args:
            measurement: Observed bounding box (cx, cy, w, h, angle)
        
        Returns:
            Updated bounding box as numpy array (cx, cy, w, h, angle)
        """
        # Handle angle wraparound: adjust measurement angle to be close to predicted
        predicted_angle = self.kf.x[4, 0]
        measured_angle = measurement[4]
        
        # Find the closest equivalent angle
        angle_diff = measured_angle - predicted_angle
        while angle_diff > np.pi:
            angle_diff -= 2 * np.pi
        while angle_diff < -np.pi:
            angle_diff += 2 * np.pi
        
        adjusted_measurement = measurement.copy()
        adjusted_measurement[4] = predicted_angle + angle_diff
        
        # Perform Kalman update
        self.kf.update(adjusted_measurement.reshape(-1, 1))
        
        # Extract updated bbox
        bbox = self.kf.x[:5].flatten()
        
        # Normalize angle
        bbox[4] = self._normalize_angle(bbox[4])
        
        return bbox
    
    def get_velocity(self) -> Tuple[float, float]:
        """
        Get the current velocity estimate.
        
        The Kalman filter maintains velocity as part of its state, which is
        continuously refined through the prediction and update steps. This
        velocity estimate is useful for motion-based association and for
        predicting object positions during extended occlusions.
        
        Returns:
            Tuple of (vx, vy) velocity components in pixels per frame
        """
        vx = float(self.kf.x[5, 0])
        vy = float(self.kf.x[6, 0])
        return (vx, vy)
    
    def get_angular_velocity(self) -> float:
        """
        Get the current angular velocity estimate.
        
        This represents how fast the object is rotating, in radians per frame.
        For vehicles in aerial footage, this is typically small but can be
        significant for vehicles making turns.
        
        Returns:
            Angular velocity in radians per frame
        """
        return float(self.kf.x[7, 0])
    
    def get_state(self) -> np.ndarray:
        """
        Get the full state vector.
        
        Returns:
            Full state as (cx, cy, w, h, angle, vx, vy, va)
        """
        return self.kf.x.flatten()
    
    def get_covariance(self) -> np.ndarray:
        """
        Get the state covariance matrix.
        
        The covariance matrix P represents uncertainty in the state estimate.
        Larger diagonal values indicate greater uncertainty in the corresponding
        state variables. This is useful for determining how reliable the
        current state estimate is.
        
        Returns:
            8x8 covariance matrix
        """
        return self.kf.P
    
    def get_position_uncertainty(self) -> float:
        """
        Get the position uncertainty (standard deviation).
        
        This provides a single number summarizing how uncertain we are about
        the object's position. It's computed as the geometric mean of the
        x and y position variances.
        
        Returns:
            Position uncertainty in pixels
        """
        var_x = self.kf.P[0, 0]
        var_y = self.kf.P[1, 1]
        return float(np.sqrt(np.sqrt(var_x * var_y)))
    
    @staticmethod
    def _normalize_angle(angle: float) -> float:
        """Normalize angle to the range [-pi, pi]."""
        while angle > np.pi:
            angle -= 2 * np.pi
        while angle < -np.pi:
            angle += 2 * np.pi
        return angle
    
    def gating_distance(
        self, 
        measurement: np.ndarray,
        only_position: bool = False
    ) -> float:
        """
        Compute the Mahalanobis distance between prediction and measurement.
        
        The Mahalanobis distance is a measure of how far a measurement is from
        the predicted measurement, normalized by the uncertainty. A large value
        indicates that the measurement is unlikely to belong to this track,
        which is useful for gating in the association step. This distance
        accounts for correlations between variables and different scales of
        uncertainty in each dimension.
        
        Args:
            measurement: Observed bounding box (cx, cy, w, h, angle)
            only_position: If True, only consider position (cx, cy) for distance
        
        Returns:
            Mahalanobis distance (dimensionless)
        """
        # Get predicted measurement and its covariance
        predicted = self.kf.H @ self.kf.x
        
        # Innovation covariance: S = H * P * H' + R
        S = self.kf.H @ self.kf.P @ self.kf.H.T + self.kf.R
        
        if only_position:
            # Only use position components
            residual = measurement[:2].reshape(-1, 1) - predicted[:2]
            S_pos = S[:2, :2]
            try:
                S_inv = np.linalg.inv(S_pos)
                dist = float(residual.T @ S_inv @ residual)
            except np.linalg.LinAlgError:
                dist = float('inf')
        else:
            # Handle angle wraparound
            residual = measurement.reshape(-1, 1) - predicted
            angle_diff = residual[4, 0]
            while angle_diff > np.pi:
                angle_diff -= 2 * np.pi
            while angle_diff < -np.pi:
                angle_diff += 2 * np.pi
            residual[4, 0] = angle_diff
            
            try:
                S_inv = np.linalg.inv(S)
                dist = float(residual.T @ S_inv @ residual)
            except np.linalg.LinAlgError:
                dist = float('inf')
        
        return dist


def create_kalman_filter(
    initial_bbox: Tuple[float, float, float, float, float],
    process_noise_scale: float = 1.0,
    measurement_noise_scale: float = 1.0,
) -> KalmanFilterOBB:
    """
    Factory function to create a Kalman filter for OBB tracking.
    
    This convenience function creates a KalmanFilterOBB with the specified
    parameters. It's the recommended way to create filters for consistency
    across the codebase.
    
    Args:
        initial_bbox: Initial bounding box (cx, cy, w, h, angle)
        process_noise_scale: Scale factor for process noise
        measurement_noise_scale: Scale factor for measurement noise
    
    Returns:
        Configured KalmanFilterOBB instance
    """
    return KalmanFilterOBB(
        initial_bbox,
        process_noise_scale=process_noise_scale,
        measurement_noise_scale=measurement_noise_scale,
    )
