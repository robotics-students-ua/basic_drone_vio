// Planar tailsitter: the quad with a wing (chapter 7).
// Mirror of 2d_quad/tailsitter_2d.py — keep the two in sync.
// Same body frame and theta as the quad: theta = 0 is hover (wing vertical),
// theta ≈ -90° is wing-borne flight to +x. The wing chord lies along z_B,
// its leading edge points along -z_B (the thrust direction).

import { Quad2D } from './quad2d.js';

export class Tailsitter2D extends Quad2D {
	constructor({ rho = 1.225, S = 0.25, CL_alpha = 4.0, CD_0 = 0.05, alpha_stall = 15 * Math.PI / 180,
		stall_sharpness = 20.0, z_ac = 0.03, ...rest } = {}) {
		super(rest);
		this.rho = rho;                 // air density (kg/m³)
		this.S = S;                     // wing area (m²)
		this.CL_alpha = CL_alpha;       // lift slope before stall (1/rad)
		this.CD_0 = CD_0;               // zero-lift drag coefficient
		this.alpha_stall = alpha_stall; // stall angle (rad)
		this.stall_sharpness = stall_sharpness;
		this.z_ac = z_ac;               // aerodynamic centre behind the CoM along +z_B (m), > 0 = stable
	}

	reset(state = {}) {
		super.reset(state);
		// faster attitude loop than the quad: in cruise lift changes ~140 m/s² per rad of pitch
		this.K_p_theta_dot = 0.6;
		this.K_p_theta = 6.0;
		this.aero_comp = true;          // use the aerodynamic model in the controllers
		this.a_max = 4.0;               // m/s², limit of the commanded acceleration, null = off
		this.theta_penalty = 2.0;       // N²/rad², prefers attitudes close to the current one
		this.alpha = 0.0;
		this.airspeed = 0.0;
		this.L = 0.0;
		this.D = 0.0;
		this.M_a = 0.0;
	}

	// --- Aerodynamics ---
	coefficients(alpha) {
		// Linear lift before stall, flat plate after; sigma blends the two
		const sigma = 1.0 / (1.0 + Math.exp(-this.stall_sharpness * (Math.abs(alpha) - this.alpha_stall)));
		const CL = (1 - sigma) * this.CL_alpha * alpha + sigma * Math.sin(2 * alpha);
		const CD = this.CD_0 + 2 * Math.sin(alpha) ** 2;
		return [CL, CD];
	}

	// Aerodynamic force (world) and moment for attitude theta and velocity (vx, vz).
	// Returns [F_x, F_z, M_y, alpha, V, L, D].
	aeroAt(theta, vx, vz) {
		const V = Math.hypot(vx, vz);
		if (V < 1e-6) return [0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0];
		const c = Math.cos(theta), s = Math.sin(theta);
		const v_bx = c * vx - s * vz;   // velocity in the body frame: R^T v
		const v_bz = s * vx + c * vz;
		const alpha = Math.atan2(v_bx, -v_bz); // 0 when the air comes onto the leading edge (-z_B)
		const [CL, CD] = this.coefficients(alpha);
		const q_S = 0.5 * this.rho * V ** 2 * this.S;
		const L = q_S * CL, D = q_S * CD;
		const ex = vx / V, ez = vz / V; // unit velocity
		const F_x = -D * ex + L * ez;   // drag against v, lift along [e_z, -e_x]
		const F_z = -D * ez - L * ex;
		const F_bx = c * F_x - s * F_z; // force across the chord
		const M_y = this.z_ac * F_bx;   // force applied at the aerodynamic centre (0, z_ac)
		return [F_x, F_z, M_y, alpha, V, L, D];
	}

	aeroWrench() {
		const a = this.aeroAt(this.theta, this.x_dot, this.z_dot);
		[, , this.M_a, this.alpha, this.airspeed, this.L, this.D] = a;
		return [a[0], a[1], a[2]];
	}

	// --- Control ---
	rateControl() {
		this.M_y_sp = this.K_p_theta_dot * (this.theta_dot_sp - this.theta_dot);
		if (this.aero_comp) {
			// feedforward: rotors cancel the aerodynamic moment
			this.M_y_sp -= this.aeroAt(this.theta, this.x_dot, this.z_dot)[2];
		}
		return [this.T_z_sp, this.M_y_sp];
	}

	// Rotors at attitude theta must add (F_x, F_z) - F_aero. They can only push
	// along -z_B with 0 <= T <= T_max. Returns [T, squared force error in N²].
	forceError(theta, F_x, F_z) {
		const a = this.aeroAt(theta, this.x_dot, this.z_dot);
		const f_x = F_x - a[0], f_z = F_z - a[1];
		const c = Math.cos(theta), s = Math.sin(theta);
		const along = -s * f_x - c * f_z;  // component along the thrust axis -z_B
		const across = c * f_x - s * f_z;  // component along x_B: rotors cannot give it
		let T = Math.max(along, 0.0);
		if (this.u_max !== null) T = Math.min(T, 2 * this.u_max);
		return [T, across ** 2 + (along - T) ** 2];
	}

	accelerationControl() {
		const n = Math.hypot(this.a_x_sp, this.a_z_sp);
		if (this.a_max !== null && n > this.a_max) {
			// gentle transitions: limit the commanded acceleration
			this.a_x_sp *= this.a_max / n;
			this.a_z_sp *= this.a_max / n;
		}
		if (!this.aero_comp) return super.accelerationControl();
		// Required force from rotors + wing (gravity removed)
		const F_x = this.m * this.a_x_sp;
		const F_z = this.m * (this.a_z_sp - this.g);
		// 1) coarse scan around the current attitude; the small penalty on the
		//    distance to theta picks the nearest of several equally good angles
		const n_grid = 72, h = 2 * Math.PI / 72;
		let best = this.theta, best_cost = Infinity;
		for (let i = 0; i <= n_grid; i++) {
			const th = this.theta - Math.PI + i * h;
			const cost = this.forceError(th, F_x, F_z)[1] + this.theta_penalty * (th - this.theta) ** 2;
			if (cost < best_cost) { best = th; best_cost = cost; }
		}
		// 2) refine by golden-section search on the force error alone
		let lo = best - h, hi = best + h;
		const k = (Math.sqrt(5) - 1) / 2;
		for (let it = 0; it < 40; it++) {
			const a = hi - k * (hi - lo), b = lo + k * (hi - lo);
			if (this.forceError(a, F_x, F_z)[1] < this.forceError(b, F_x, F_z)[1]) hi = b;
			else lo = a;
		}
		this.theta_sp = 0.5 * (lo + hi);
		this.T_z_sp = this.forceError(this.theta_sp, F_x, F_z)[0];
		return this.attControl();
	}
}
