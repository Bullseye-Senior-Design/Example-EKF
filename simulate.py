import numpy as np
from ekf import ExtendedKalmanFilter
from sensors import IMUSimulator, UWBSimulator


def run_simulation(duration=20.0, dt=0.1):
    steps = int(duration / dt)

    # ground truth state: px,py,vx,vy,yaw
    x_true = np.array([0.0, 0.0, 1.0, 0.5, 0.0])

    # simple constant accel in world frame (for testing): forward acceleration 0
    true_accel_world = np.array([0.0, 0.0])
    true_yaw_rate = 0.02  # rad/s

    imu = IMUSimulator(accel_noise_std=0.05, gyro_noise_std=0.005)
    uwb = UWBSimulator(pos_noise_std=0.2, dropout_prob=0.1)

    ekf = ExtendedKalmanFilter()

    traj_true = []
    traj_est = []
    traj_meas = []

    for k in range(steps):
        # propagate true state
        px, py, vx, vy, yaw = x_true
        # constant velocity motion with yaw rate
        px += vx * dt
        py += vy * dt
        yaw += true_yaw_rate * dt
        x_true = np.array([px, py, vx, vy, yaw])

        # IMU measures acceleration (here zero) and yaw rate
        u = imu.measure(true_accel_world, yaw, true_yaw_rate)

        ekf.predict(u, dt)

        z = uwb.measure(x_true[0:2])
        traj_true.append(x_true.copy())
        if z is not None:
            R = np.diag([0.2**2, 0.2**2])
            ekf.update_position(z, R)
            traj_meas.append(z)
        else:
            traj_meas.append(None)

        traj_est.append(ekf.get_state())

    return np.array(traj_true), np.array(traj_est), traj_meas


def rmse(a, b):
    return np.sqrt(np.mean((a - b) ** 2, axis=0))


if __name__ == '__main__':
    true, est, meas = run_simulation()
    pos_rmse = rmse(true[:, 0:2], est[:, 0:2])
    print(f"Position RMSE (x,y): {pos_rmse}")
    print("Final true:", true[-1])
    print("Final est:", est[-1])
