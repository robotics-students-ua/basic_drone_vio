// Pursuit guidance for a moving target (chapter 8).
// Mirror of 2d_quad/pursuit.py — keep the two in sync.
//
//   r = p_target - p        line of sight (LOS), R = |r|
//   u = v / |v|             current flight direction
//   b = (-sin θ, -cos θ)    longitudinal (thrust) axis of the tailsitter, -z_B
//   eta = angle(u, r)       heading error, sin(eta) = (u × r) / R
//                           (NED: eta > 0 means the target is below the path)
//
// direct: direct (attitude) pursuit, the axis b points at the target and
//         thrust holds the speed; the velocity lags the LOS by α.
// pure:   pure (velocity) pursuit, v_sp = V_cmd · r / R.
// arc:    pure pursuit by curvature (Coulter, as in route.js): the arc
//         tangent to v through the target, a_n = 2 V² sin(eta) / R.
// pn:     proportional navigation, a_n = N V dλ/dt with λ = atan2(r_z, r_x)
//         and dλ/dt = (r × dr/dt) / R², dr/dt = v_target - v. It keeps the
//         LOS direction constant: a collision course ahead of the target.
// All share the speed law, so only what is pointed at the target differs.
// Tail chase (target toward +x): trail the target by R_STANDOFF at its speed.
// Head-on (target toward -x): V_cmd = V_max; the planar tailsitter cannot turn
// around, so the engagement ends once the target is behind the flight path
// (targetPassed).

export const R_STANDOFF = 30; // m, distance kept behind the target
const K_R = 0.15;             // 1/s, closing speed per metre of extra range
const V_MIN = 15;             // m/s, slowest wing-borne speed used in cruise
const R_MIN = 30;             // m, bounds the curvature gain of 'arc' at short range
const N_PN = 3;               // navigation constant of 'pn'

export function speedCommand(R, targetVx, maxSpeed) {
	if (targetVx < 0) return maxSpeed; // head-on: close as fast as possible
	return Math.min(Math.max(targetVx + K_R * (R - R_STANDOFF), V_MIN), maxSpeed);
}

// True once the target is behind the flight path: the head-on pass is over.
export function targetPassed(eta) {
	return Math.abs(eta) > Math.PI / 2;
}

// Set the aircraft's setpoints for one step. The target flies level with
// velocity (targetVx, 0); targetVx < 0 means toward -x. Returns { R, eta }.
export function pursue(aircraft, method, targetX, targetZ, targetVx, maxSpeed) {
	const dx = targetX - aircraft.x, dz = targetZ - aircraft.z;
	const R = Math.hypot(dx, dz);
	const V = Math.hypot(aircraft.x_dot, aircraft.z_dot);
	const ux = V > 1e-6 ? aircraft.x_dot / V : 1;
	const uz = V > 1e-6 ? aircraft.z_dot / V : 0;
	const eta = Math.atan2(ux * dz - uz * dx, ux * dx + uz * dz);
	const V_cmd = speedCommand(R, targetVx, maxSpeed);
	if (method === 'direct') {
		// Axis on the target: -z_B = (-sin θ, -cos θ) = r / R
		const theta = Math.atan2(-dx, -dz);
		const bx = -Math.sin(theta), bz = -Math.cos(theta);
		// Thrust along b: speed P-term plus what drag and gravity take away along b
		const [F_x, F_z] = aircraft.aeroAt(aircraft.theta, aircraft.x_dot, aircraft.z_dot);
		const T = aircraft.m * aircraft.k_p_v * (V_cmd - V) - (F_x * bx + (F_z + aircraft.m * aircraft.g) * bz);
		aircraft.setMode('stab');
		aircraft.theta_sp = theta;
		aircraft.T_z_sp = Math.max(T, 0);
	} else if (method === 'pure') {
		aircraft.setMode('velocity');
		aircraft.x_dot_sp = V_cmd * dx / R;
		aircraft.z_dot_sp = V_cmd * dz / R;
	} else if (method === 'arc' || method === 'pn') {
		let a_n;
		if (method === 'arc') {
			a_n = 2 * V ** 2 * Math.sin(eta) / Math.max(R, R_MIN);
		} else {
			const rDotX = targetVx - aircraft.x_dot, rDotZ = -aircraft.z_dot;
			const lambdaDot = (dx * rDotZ - dz * rDotX) / R ** 2;
			a_n = N_PN * V * lambdaDot;
		}
		const a_t = aircraft.k_p_v * (V_cmd - V);
		aircraft.setMode('acceleration');
		// a_n acts along the normal n = (-uz, ux); eta > 0 means the target lies
		// on the n side of the flight path, so a_n > 0 turns toward it
		aircraft.a_x_sp = a_t * ux - a_n * uz;
		aircraft.a_z_sp = a_t * uz + a_n * ux;
	} else {
		throw new Error(`unknown pursuit method ${method}`);
	}
	return { R, eta };
}
