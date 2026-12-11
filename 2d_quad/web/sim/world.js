// Simulation wrapper around Quad2D: fixed-step clock, ground contact,
// pilot input per mode, trail. Kept free of DOM code.

import { Quad2D, MODES } from './quad2d.js';
import { Tailsitter2D } from './tailsitter2d.js';

export const VEHICLES = {
	quad: () => new Quad2D(),
	tailsitter: () => new Tailsitter2D(),
};

// Step sizes per key press, as in 2.dynamics_online.py
export const STEPS = {
	thrust: 0.1,   // N
	torque: 0.001, // N·m
	rate: 0.01,    // rad/s
	angle: 0.1,    // rad
	accel: 1.0,    // m/s²
	vel: 1.0,      // m/s
	pos: 1.0,      // m
};

const CRASH_SPEED = 3.0;   // m/s, vertical touchdown speed that counts as a crash
const CRASH_ANGLE = 0.8;   // rad, |theta| at touchdown that counts as a crash
const GROUND_FRICTION = 0.95;
const TRAIL_LENGTH = 3000;
export const TRANSITION_SPEED = 15; // m/s, cruise speed for the tailsitter transition button
const PITCH_RAMP_Z = -100;   // m, launch threshold and cruise altitude
const CLIMB_SPEED = 11;    // m/s, upward speed setpoint until the pitch ramp starts
const PITCH_RAMP_TIME = 2;   // s
// The tailsitter stands on the trailing edges of its wings, below the CoM
const GEAR_HEIGHT = { quad: 0, tailsitter: 0.33 };

export class World {
	constructor(vehicle = 'quad') {
		this.setVehicle(vehicle);
	}

	// Swap the airframe; starts again from hover in the same mode
	setVehicle(vehicle) {
		if (!(vehicle in VEHICLES)) return;
		const mode = this.quad?.mode ?? 'stab';
		this.vehicle = vehicle;
		this.quad = VEHICLES[vehicle]();
		this.reset();
		this.setMode(mode);
	}

	get isTailsitter() {
		return this.vehicle === 'tailsitter';
	}

	// Tailsitter: switch to velocity mode and fly to cruise speed, or back to hover
	toggleTransition() {
		this.pitchRamp = null;
		const q = this.quad;
		const cruising = q.mode === 'velocity' && Math.abs(q.x_dot_sp) >= TRANSITION_SPEED - 1e-6;
		if (q.mode !== 'velocity') this.setMode('velocity');
		const dir = Math.abs(q.x_dot) > 1 ? Math.sign(q.x_dot) : 1;
		q.x_dot_sp = cruising ? 0 : dir * TRANSITION_SPEED;
		q.z_dot_sp = 0;
	}

	startPitchRamp() {
		if (!this.isTailsitter) return;
		this.reset({ z: -GEAR_HEIGHT.tailsitter });
		this.setMode('stab');
		this.pitchRamp = { phase: 'climb', step: 0 };
	}

	updatePitchRamp() {
		// Same sequence as simulate_pitch_ramp() in 4.tailsitter_transition.py.
		const q = this.quad;
		const ramp = this.pitchRamp;
		if (ramp.phase === 'climb' && q.z <= PITCH_RAMP_Z) ramp.phase = 'ramp';
		if (ramp.phase === 'climb') {
			const aZ = Math.max(-q.a_max, Math.min(q.a_max, q.k_p_v * (-CLIMB_SPEED - q.z_dot)));
			q.T_z_sp = q.m * (q.g - aZ);
			return;
		}
		if (ramp.phase === 'ramp') {
			const rampSteps = Math.round(PITCH_RAMP_TIME / q.dt);
			if (ramp.step <= rampSteps) {
				q.theta_sp = -Math.PI / 2 * (ramp.step / rampSteps);
				q.T_z_sp = q.m * q.g;
				ramp.step++;
				return;
			}
			ramp.phase = 'cruise';
			q.setMode('velocity');
		}
		q.x_dot_sp = TRANSITION_SPEED;
		q.z_dot_sp = q.k_p_z * (PITCH_RAMP_Z - q.z);
	}

	reset(state) {
		this.quad.reset(state);
		this.quad.T_z_sp = this.quad.m * this.quad.g;
		this.t = 0;
		this.accumulator = 0;
		this.crashed = false;
		this.onGround = false;
		this.trail = [];
		this.setMode(this.quad.mode);
	}

	// Switching mode starts the new mode from a neutral, safe setpoint
	setMode(mode) {
		if (!MODES.includes(mode)) return;
		this.pitchRamp = null;
		const q = this.quad;
		q.setMode(mode);
		switch (mode) {
			case 'crash': q.M_y_sp = 0; break;
			case 'acro': q.theta_dot_sp = 0; break;
			case 'stab': q.theta_sp = 0; break;
			case 'acceleration': q.a_x_sp = 0; q.a_z_sp = 0; break;
			case 'velocity': q.x_dot_sp = 0; q.z_dot_sp = 0; break;
			case 'position': q.x_sp = Math.round(q.x); q.z_sp = Math.min(Math.round(q.z), -1); break;
		}
	}

	cycleMode() {
		const i = MODES.indexOf(this.quad.mode);
		this.setMode(MODES[(i + 1) % MODES.length]);
	}

	// Pilot input: dx, dz in {-1, 0, 1}; dx = +1 means "right", dz = -1 means "up"
	input(dx, dz) {
		this.pitchRamp = null;
		const q = this.quad;
		switch (q.mode) {
			case 'crash':
				q.T_z_sp -= dz * STEPS.thrust;
				q.M_y_sp -= dx * STEPS.torque; // right = nose down = negative moment
				break;
			case 'acro':
				q.T_z_sp -= dz * STEPS.thrust;
				q.theta_dot_sp -= dx * STEPS.rate;
				break;
			case 'stab':
				q.T_z_sp -= dz * STEPS.thrust;
				q.theta_sp -= dx * STEPS.angle;
				break;
			case 'acceleration':
				q.a_x_sp += dx * STEPS.accel;
				q.a_z_sp += dz * STEPS.accel;
				break;
			case 'velocity':
				q.x_dot_sp += dx * STEPS.vel;
				q.z_dot_sp += dz * STEPS.vel;
				break;
			case 'position':
				q.x_sp += dx * STEPS.pos;
				q.z_sp = Math.min(q.z_sp + dz * STEPS.pos, 0);
				break;
		}
	}

	// "Let go of the sticks": neutral setpoint for the active mode
	neutral() {
		const q = this.quad;
		if (['crash', 'acro', 'stab'].includes(q.mode)) q.T_z_sp = q.m * q.g;
		this.setMode(q.mode);
	}

	// Advance by wall-clock time `elapsed` (s) using fixed steps of quad.dt
	advance(elapsed) {
		if (this.crashed) return;
		const dt = this.quad.dt;
		this.accumulator += Math.min(elapsed, 0.1);
		while (this.accumulator >= dt) {
			this.stepOnce();
			this.accumulator -= dt;
			if (this.crashed) break;
		}
	}

	stepOnce() {
		const q = this.quad;
		if (this.pitchRamp) this.updatePitchRamp();
		q.updateControl();
		q.step();
		this.t += q.dt;
		this.groundContact();
		const last = this.trail[this.trail.length - 1];
		if (!last || Math.hypot(q.x - last[0], q.z - last[1]) > 0.05) {
			this.trail.push([q.x, q.z]);
			if (this.trail.length > TRAIL_LENGTH) this.trail.shift();
		}
	}

	groundContact() {
		const q = this.quad;
		const z_ground = -GEAR_HEIGHT[this.vehicle];
		this.onGround = q.z >= z_ground;
		if (!this.onGround) return;
		if (q.z_dot > CRASH_SPEED || Math.abs(q.theta) > CRASH_ANGLE) {
			this.crashed = true;
		}
		q.z = z_ground;
		q.z_dot = Math.min(q.z_dot, 0);
		q.x_dot *= GROUND_FRICTION;
		if (!this.crashed) {
			// lands level on its skids (tailsitter: on its tail)
			q.theta = 0;
			q.theta_dot = 0;
		}
	}
}
