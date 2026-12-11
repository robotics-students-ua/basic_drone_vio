// Planar quadrotor: dynamics + cascaded controllers.
// Mirror of 2d_quad/quad_2d.py — keep the two in sync.
// Frame: x right, z down (NED), y toward the viewer, theta > 0 = nose up.

export const MODES = ['crash', 'acro', 'stab', 'acceleration', 'velocity', 'position'];

export class Quad2D {
	constructor({ m = 1.0, I_yy = 0.1, g = 9.81, r = 0.5, dt = 0.01, u_max = null, motor_tau = 0.0 } = {}) {
		this.m = m;
		this.I_yy = I_yy;
		this.g = g;
		this.r = r;
		this.dt = dt;
		this.u_max = u_max;         // max thrust per rotor (N), null = unlimited
		this.motor_tau = motor_tau; // motor time constant (s), 0 = instant
		this.reset();
	}

	reset({ x = 0.0, z = -10.0, theta = 0.0, x_dot = 0.0, z_dot = 0.0, theta_dot = 0.0 } = {}) {
		this.x = x;
		this.z = z;
		this.theta = theta;
		this.x_dot = x_dot;
		this.z_dot = z_dot;
		this.theta_dot = theta_dot;
		this.u1 = 0.0;
		this.u2 = 0.0;
		this.T_z_sp = this.m * this.g;
		this.M_y_sp = 0.0;
		this.theta_dot_sp = 0.0;
		this.theta_sp = 0.0;
		this.x_dot_sp = 0.0;
		this.z_dot_sp = 0.0;
		this.a_x_sp = 0.0;
		this.a_z_sp = 0.0;
		this.x_sp = 0.0;
		this.z_sp = 0.0;
		this.mode = 'stab';
		this.K_p_theta_dot = 0.2;
		this.K_p_theta = 2.0;
		this.K_d = 1.0;
		this.k_p_v = 1.0;
		this.k_p_x = 0.3;
		this.k_p_z = 0.5;
		this.k_i_v = 0.0;          // integral gain of the velocity loop, 0 = P only
		this.a_int = [0.0, 0.0];   // integral term (m/s²)
		this.a_int_max = 3.0;      // anti-windup clamp on the integral term (m/s²)
		this.theta_max = null;     // tilt limit (rad), null = unlimited
		this.F_dist = [0.0, 0.0];  // external force in the world frame, e.g. wind (N)
		this.x_ddot = 0.0;
		this.z_ddot = 0.0;
	}

	allocate(T, M) {
		// [-1 -1; r -r] [u1 u2]^T = [-T, M]^T
		const u1 = T / 2 + M / (2 * this.r);
		const u2 = T / 2 - M / (2 * this.r);
		if (this.u_max === null) return [u1, u2];
		// Saturation with moment priority: shift both rotors equally (keeps M, gives up T)
		const lo = Math.min(u1, u2), hi = Math.max(u1, u2);
		let shift = 0.0;
		if (hi - lo > this.u_max) shift = this.u_max / 2 - (lo + hi) / 2;
		else if (hi > this.u_max) shift = this.u_max - hi;
		else if (lo < 0) shift = -lo;
		const clip = (u) => Math.min(Math.max(u, 0), this.u_max);
		return [clip(u1 + shift), clip(u2 + shift)];
	}

	step() {
		const [u1_cmd, u2_cmd] = this.allocate(this.T_z_sp, this.M_y_sp);
		// Motor lag: first-order response to the command
		if (this.motor_tau > 0) {
			const alpha = Math.min(this.dt / this.motor_tau, 1.0);
			this.u1 += (u1_cmd - this.u1) * alpha;
			this.u2 += (u2_cmd - this.u2) * alpha;
		} else {
			this.u1 = u1_cmd;
			this.u2 = u2_cmd;
		}
		// Physics update (aerodynamic wrench is zero for the quad, see tailsitter2d.js)
		const [F_a_x, F_a_z, M_a] = this.aeroWrench();
		const T = this.u1 + this.u2;
		const x_ddot = -T * Math.sin(this.theta) / this.m + (this.F_dist[0] + F_a_x) / this.m;
		const z_ddot = this.g - T * Math.cos(this.theta) / this.m + (this.F_dist[1] + F_a_z) / this.m;
		const theta_ddot = (this.r * (this.u1 - this.u2) + M_a) / this.I_yy;
		this.x_ddot = x_ddot;
		this.z_ddot = z_ddot;

		this.x_dot += x_ddot * this.dt;
		this.z_dot += z_ddot * this.dt;
		this.theta_dot += theta_ddot * this.dt;

		this.x += this.x_dot * this.dt;
		this.z += this.z_dot * this.dt;
		this.theta += this.theta_dot * this.dt;

		return this.getState();
	}

	// Aerodynamic force (world frame, N) and pitch moment (N·m). The quad ignores them.
	aeroWrench() {
		return [0.0, 0.0, 0.0];
	}

	getState() {
		return [this.x, this.z, this.theta, this.x_dot, this.z_dot, this.theta_dot];
	}

	// --- Control Modes ---
	crashControl() {
		return [this.T_z_sp, this.M_y_sp];
	}

	rateControl() {
		this.M_y_sp = this.K_p_theta_dot * (this.theta_dot_sp - this.theta_dot);
		return [this.T_z_sp, this.M_y_sp];
	}

	attControl() {
		this.theta_dot_sp = this.K_p_theta * (this.theta_sp - this.theta);
		return this.rateControl();
	}

	accelerationControl() {
		const F_x_sp = this.m * this.a_x_sp;
		const F_z_sp = this.m * (this.g - this.a_z_sp);
		this.T_z_sp = Math.hypot(F_x_sp, F_z_sp);
		this.theta_sp = Math.atan2(-F_x_sp, F_z_sp);
		if (this.theta_max !== null && Math.abs(this.theta_sp) > this.theta_max) {
			// keep the vertical force, give up horizontal acceleration
			this.theta_sp = Math.sign(this.theta_sp) * this.theta_max;
			this.T_z_sp = F_z_sp / Math.cos(this.theta_max);
		}
		return this.attControl();
	}

	velocityControl() {
		const error_x = this.x_dot_sp - this.x_dot;
		const error_z = this.z_dot_sp - this.z_dot;
		if (this.k_i_v > 0) {
			const clamp = (a) => Math.min(Math.max(a, -this.a_int_max), this.a_int_max);
			this.a_int = [
				clamp(this.a_int[0] + this.k_i_v * error_x * this.dt),
				clamp(this.a_int[1] + this.k_i_v * error_z * this.dt),
			];
		}
		this.a_x_sp = this.k_p_v * error_x + this.a_int[0];
		this.a_z_sp = this.k_p_v * error_z + this.a_int[1];
		return this.accelerationControl();
	}

	positionControl() {
		const error_x = this.x_sp - this.x;
		const error_z = this.z_sp - this.z;
		this.x_dot_sp = this.k_p_x * error_x;
		this.z_dot_sp = this.k_p_z * error_z;
		return this.velocityControl();
	}

	setMode(mode) {
		this.mode = mode;
	}

	updateControl() {
		switch (this.mode) {
			case 'position': return this.positionControl();
			case 'velocity': return this.velocityControl();
			case 'acceleration': return this.accelerationControl();
			case 'stab': return this.attControl();
			case 'acro': return this.rateControl();
			default: return this.crashControl();
		}
	}
}
