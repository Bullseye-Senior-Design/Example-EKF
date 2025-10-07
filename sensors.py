import numpy as np


class IMUSimulator:
    """Simulate IMU providing linear acceleration in body frame and yaw rate."""

    def __init__(self, accel_noise_std=0.1, gyro_noise_std=0.01):
        self.ax_std = accel_noise_std
        self.gyro_std = gyro_noise_std

    def measure(self, true_accel_world, yaw, true_yaw_rate):
        # rotate world accel into body frame
        c = np.cos(yaw)
        s = np.sin(yaw)
        ax_b = c * true_accel_world[0] + s * true_accel_world[1]
        ay_b = -s * true_accel_world[0] + c * true_accel_world[1]

        # add noise
        ax_b += np.random.randn() * self.ax_std
        ay_b += np.random.randn() * self.ax_std
        yaw_rate_m = true_yaw_rate + np.random.randn() * self.gyro_std

        return np.array([ax_b, ay_b, yaw_rate_m])


class UWBSimulator:
    """Simulate UWB position measurements with occasional dropout."""

    def __init__(self, pos_noise_std=0.2, dropout_prob=0.05):
        self.std = pos_noise_std
        self.dropout = dropout_prob

    def measure(self, true_pos):
        if np.random.rand() < self.dropout:
            return None
        z = true_pos + np.random.randn(2) * self.std
        return z
