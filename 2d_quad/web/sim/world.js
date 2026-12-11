// Simulation wrapper around Quad2D: fixed-step clock, ground contact,
// pilot input per mode, trail. Kept free of DOM code.

import { Quad2D, MODES } from './quad2d.js';
import { Tailsitter2D } from './tailsitter2d.js';
import { LESSON_ROUTE, followLessonRoute } from './route.js';
import { pursue, targetPassed } from './pursuit.js';
import { Radar } from './radar.js';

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
export const MAX_PITCH_RAMP_SPEED = 30; // m/s, maximum post-transition cruise setpoint
const PITCH_RAMP_Z = -100;   // m, launch threshold and cruise altitude
const CLIMB_SPEED = 11;    // m/s, upward speed setpoint until the pitch ramp starts
const PITCH_RAMP_TIME = 2;   // s
const CRUISE_SPEED_SLEW = 1; // m/s², rate of change of the cruise speed setpoint
const TARGET_START_X = 20;   // m, level-cruise lesson
const TARGET_Z = -100;       // m (NED), level-cruise lesson
const TARGET_SPEED = 20;     // m/s toward +x
// Pursuit target: start x stays >= 0 so the target is still ahead when guidance starts
export const PURSUIT_TARGET = {
	height: 150, speed: 20, startX: 20,
	minHeight: 60, maxHeight: 200, minSpeed: 15, maxSpeed: 28, minStartX: 0, maxStartX: 1500,
};
// Guidance after the pitch ramp: route following or chasing the moving target
const PURSUIT_METHODS = { 'target-direct': 'direct', 'target-pure': 'pure', 'target-arc': 'arc', 'target-pn': 'pn' };
// The tailsitter stands on the trailing edges of its wings, below the CoM
const GEAR_HEIGHT = { quad: 0, tailsitter: 0.33 };

export class World {
	constructor(vehicle = 'quad') {
		this.pitchRampCruiseSpeed = TRANSITION_SPEED;
		this.pitchRampGuidance = 'cruise';
		this.targetHeight = PURSUIT_TARGET.height;
		this.targetSpeed = PURSUIT_TARGET.speed;
		this.targetStartX = PURSUIT_TARGET.startX;
		this.targetDirection = 1; // +1: toward +x (tail chase), -1: toward -x (head-on)
		this.radar = new Radar();
		this.radarGuidance = false; // pursuit guidance from radar measurements instead of true positions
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

	get target() {
		if (!this.targetActive) return null;
		const { startX, vx, z } = this.targetMotion;
		return { startX, x: startX + vx * this.t, z };
	}

	get isPursuit() {
		return this.pitchRamp?.guidance in PURSUIT_METHODS;
	}

	// The radar runs once a target mode is selected, even before the launch
	get radarActive() {
		return this.isTailsitter && (this.isPursuit || this.pitchRampGuidance in PURSUIT_METHODS);
	}

	get lessonRoute() {
		const guidance = this.pitchRamp?.guidance;
		return guidance === 'waypoint' || guidance === 'pure-pursuit' ? LESSON_ROUTE : null;
	}

	get isCruising() {
		const q = this.quad;
		return this.pitchRamp?.phase === 'cruise' ||
			(q.mode === 'velocity' && Math.abs(q.x_dot_sp) >= TRANSITION_SPEED - 1e-6);
	}

	// Tailsitter: switch to velocity mode and fly to cruise speed, or back to hover
	toggleTransition() {
		const cruising = this.isCruising;
		this.pitchRamp = null;
		const q = this.quad;
		if (q.mode !== 'velocity') this.setMode('velocity');
		const dir = Math.abs(q.x_dot) > 1 ? Math.sign(q.x_dot) : 1;
		q.x_dot_sp = cruising ? 0 : dir * TRANSITION_SPEED;
		q.z_dot_sp = 0;
	}

	startPitchRamp() {
		if (!this.isTailsitter) return;
		this.reset({ z: -GEAR_HEIGHT.tailsitter });
		this.setMode('stab');
		const guidance = this.pitchRampGuidance;
		this.pitchRamp = {
			phase: 'climb', step: 0, guidance, speed: TRANSITION_SPEED, routePoint: null, pursuit: null,
			passZ: null, // altitude held after a head-on target has passed
		};
		this.targetActive = guidance === 'cruise' || guidance in PURSUIT_METHODS;
		// Fixed for the whole run, so moving a slider takes effect at the next launch
		this.targetMotion = guidance in PURSUIT_METHODS
			? { startX: this.targetStartX, vx: this.targetDirection * this.targetSpeed, z: -this.targetHeight }
			: { startX: TARGET_START_X, vx: TARGET_SPEED, z: TARGET_Z };
	}

	setTargetHeight(height) {
		if (Number.isFinite(height)) {
			this.targetHeight = Math.max(PURSUIT_TARGET.minHeight, Math.min(PURSUIT_TARGET.maxHeight, height));
		}
	}

	setTargetStartX(x) {
		if (Number.isFinite(x)) {
			this.targetStartX = Math.max(PURSUIT_TARGET.minStartX, Math.min(PURSUIT_TARGET.maxStartX, x));
		}
	}

	setTargetSpeed(speed) {
		if (Number.isFinite(speed)) {
			this.targetSpeed = Math.max(PURSUIT_TARGET.minSpeed, Math.min(PURSUIT_TARGET.maxSpeed, speed));
		}
	}

	setPitchRampCruiseSpeed(speed) {
		if (Number.isFinite(speed)) {
			this.pitchRampCruiseSpeed = Math.max(TRANSITION_SPEED, Math.min(MAX_PITCH_RAMP_SPEED, speed));
		}
	}

	updatePitchRamp() {
		// The vertical launch and pitch ramp match simulate_pitch_ramp() in Python.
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
				// PN pitches to the left (θ → +90°, flight toward -x); the others to the right
				const side = ramp.guidance === 'target-pn' ? 1 : -1;
				q.theta_sp = side * Math.PI / 2 * (ramp.step / rampSteps);
				q.T_z_sp = q.m * q.g;
				ramp.step++;
				return;
			}
			ramp.phase = 'cruise';
		}
		const maxSpeedChange = CRUISE_SPEED_SLEW * q.dt;
		const speedError = this.pitchRampCruiseSpeed - ramp.speed;
		ramp.speed += Math.max(-maxSpeedChange, Math.min(maxSpeedChange, speedError));
		const method = PURSUIT_METHODS[ramp.guidance];
		if (method && ramp.passZ === null) {
			let { x: targetX, z: targetZ } = this.target;
			const meas = this.radar;
			if (this.radarGuidance && meas.aircraft && meas.target) {
				// Only the measured relative vector is known: put it at the true aircraft position
				targetX = q.x + meas.target.x - meas.aircraft.x;
				targetZ = q.z + meas.target.z - meas.aircraft.z;
			}
			const vx = this.targetMotion.vx;
			ramp.pursuit = pursue(q, method, targetX, targetZ, vx, ramp.speed);
			if (vx >= 0 || !targetPassed(ramp.pursuit.eta)) return;
			ramp.passZ = q.z;
		}
		if (ramp.passZ !== null) {
			q.setMode('velocity');
			q.x_dot_sp = ramp.speed;
			q.z_dot_sp = q.k_p_z * (ramp.passZ - q.z);
			return;
		}
		if (ramp.guidance !== 'cruise') {
			ramp.routePoint = followLessonRoute(q, ramp.guidance, ramp.speed);
			if (ramp.routePoint) return;
		}
		q.setMode('velocity');
		q.x_dot_sp = ramp.speed;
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
		this.targetActive = false;
		this.radar?.reset();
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
		if (this.radarActive) this.radar.update(this.t, q, this.target);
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
