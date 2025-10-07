from simulate import run_simulation, rmse


def main():
	true, est, meas = run_simulation(duration=20.0, dt=0.1)
	pos_rmse = rmse(true[:, 0:2], est[:, 0:2])
	vel_rmse = rmse(true[:, 2:4], est[:, 2:4])
	print(f"Position RMSE (x,y): {pos_rmse}")
	print(f"Velocity RMSE (vx,vy): {vel_rmse}")
	print("Sample true/est at final timestep:")
	print("true:", true[-1])
	print("est :", est[-1])


if __name__ == '__main__':
	main()
