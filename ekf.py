import numpy as np


class ExtendedKalmanFilter:
    """A simple EKF for 2D position/velocity+yaw using IMU accel (body frame) and UWB position measurements.

    State vector: [px, py, vx, vy, yaw]
    Control (from IMU): [ax_body, ay_body, yaw_rate]
    """

    def __init__(self, x0=None, P0=None, Q=None):
        if x0 is None:
            x0 = np.zeros(5)
        if P0 is None:
            P0 = np.eye(5) * 1.0
        if Q is None:
            Q = np.diag([0.1, 0.1, 0.5, 0.5, 0.01])

        self.x = x0.astype(float)
        self.P = P0.astype(float)
        self.Q = Q.astype(float)

    def f(self, x, u, dt):
        # nonlinear process model
        px, py, vx, vy, yaw = x
        ax_b, ay_b, yaw_rate = u

        # rotate body accel into world frame
        c = np.cos(yaw)
        s = np.sin(yaw)
        ax_w = c * ax_b - s * ay_b
        ay_w = s * ax_b + c * ay_b

        px_new = px + vx * dt + 0.5 * ax_w * dt * dt
        py_new = py + vy * dt + 0.5 * ay_w * dt * dt
        vx_new = vx + ax_w * dt
        vy_new = vy + ay_w * dt
        yaw_new = yaw + yaw_rate * dt

        return np.array([px_new, py_new, vx_new, vy_new, yaw_new])

    def predict(self, u, dt):
        # Predict state via nonlinear model
        self.x = self.f(self.x, u, dt)

        # compute Jacobian F numerically
        eps = 1e-5
        n = self.x.shape[0]
        F = np.zeros((n, n))
        for i in range(n):
            dx = np.zeros(n)
            dx[i] = eps
            fp = self.f(self.x + dx, u, dt)
            fm = self.f(self.x - dx, u, dt)
            F[:, i] = (fp - fm) / (2 * eps)

        # propagate covariance
        self.P = F @ self.P @ F.T + self.Q

    def H_position(self, x):
        # measurement model for UWB giving (px, py)
        H = np.zeros((2, 5))
        H[0, 0] = 1.0
        H[1, 1] = 1.0
        z = x[0:2]
        return z, H

    def update_position(self, z, R):
        z_pred, H = self.H_position(self.x)
        y = z - z_pred
        S = H @ self.P @ H.T + R
        K = self.P @ H.T @ np.linalg.inv(S)
        self.x = self.x + K @ y
        I = np.eye(self.P.shape[0])
        self.P = (I - K @ H) @ self.P

    def get_state(self):
        return self.x.copy()
