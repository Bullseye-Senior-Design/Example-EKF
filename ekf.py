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

        self.x = x0.astype(float)  # self.x: state vector [px, py, vx, vy, yaw]
        self.P = P0.astype(float)  # self.P: state covariance matrix
        self.Q = Q.astype(float)  # self.Q: process noise covariance

    def f(self, x, u, dt):
        # nonlinear process model
        px, py, vx, vy, yaw = x
        # px: position x
        # py: position y
        # vx: velocity x
        # vy: velocity y
        # yaw: heading (rad)

        ax_b, ay_b, yaw_rate = u
        # ax_b: accel x in body frame
        # ay_b: accel y in body frame
        # yaw_rate: angular rate around z (rad/s)

        # rotate body accel into world frame
        c = np.cos(yaw)  # c: cos(yaw)
        s = np.sin(yaw)  # s: sin(yaw)
        ax_w = c * ax_b - s * ay_b  # ax_w: accel x in world frame
        ay_w = s * ax_b + c * ay_b  # ay_w: accel y in world frame

        px_new = px + vx * dt + 0.5 * ax_w * dt * dt  # px_new: predicted position x
        py_new = py + vy * dt + 0.5 * ay_w * dt * dt  # py_new: predicted position y
        vx_new = vx + ax_w * dt  # vx_new: predicted velocity x
        vy_new = vy + ay_w * dt  # vy_new: predicted velocity y
        yaw_new = yaw + yaw_rate * dt  # yaw_new: predicted heading

        return np.array([px_new, py_new, vx_new, vy_new, yaw_new])

    def predict(self, u, dt):
        # Predict state via nonlinear model
        self.x = self.f(self.x, u, dt)  # self.x: updated/predicted state after motion

        # compute Jacobian F numerically
        eps = 1e-5  # eps: finite difference step for numerical Jacobian
        n = self.x.shape[0]  # n: state dimension (5)
        F = np.zeros((n, n))  # F: state transition Jacobian matrix
        for i in range(n):
            dx = np.zeros(n)  # dx: perturbation vector for FD
            dx[i] = eps
            fp = self.f(self.x + dx, u, dt)  # fp: f(x+dx)
            fm = self.f(self.x - dx, u, dt)  # fm: f(x-dx)
            F[:, i] = (fp - fm) / (2 * eps)

        # propagate covariance: P = F P F^T + Q
        self.P = F @ self.P @ F.T + self.Q

    def H_position(self, x):
        # measurement model for UWB giving (px, py)
        H = np.zeros((2, 5))
        H[0, 0] = 1.0
        H[1, 1] = 1.0
        z = x[0:2]  # z: predicted measurement [px, py]
        # H: measurement Jacobian mapping state -> position
        return z, H

    def update_position(self, z, R):
        z_pred, H = self.H_position(self.x)
        # z_pred: predicted measurement from current state
        # H: measurement Jacobian from H_position
        y = z - z_pred  # y: innovation (measurement residual)
        S = H @ self.P @ H.T + R  # S: innovation covariance
        K = self.P @ H.T @ np.linalg.inv(S)  # K: Kalman gain
        self.x = self.x + K @ y  # self.x: updated state after measurement
        I = np.eye(self.P.shape[0])  # I: identity matrix sized to state
        self.P = (I - K @ H) @ self.P  # self.P: updated covariance after measurement

    def get_state(self):
        return self.x.copy()
