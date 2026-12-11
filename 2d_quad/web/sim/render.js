// Canvas view: world grid, ground, trail, drone, rotor thrust, setpoints,
// and (optionally) the camera: stripes, field of view, landmark rays, pose estimate.
// World frame is NED (x right, z down), so screen y follows z directly.

import { STRIPE, stripeAt, IMAGE_WIDTH, project } from './vision.js';
import { RADAR } from './radar.js';

const DEFAULT_MAX_PX_PER_M = 40;
const MIN_VIEW_HEIGHT_M = 16; // zoom out on short screens so ~16 m fit vertically
const MIN_ZOOM = 1 / 8;
const MAX_ZOOM = 4;
const CAMERA_LAG = 0.08;      // 0..1, fraction of the gap closed per frame
const GROUND_MARGIN = 48;     // px kept below the ground line
const TOP_MARGIN = 60;        // px kept above the drone
const TOP_MARGIN_IMAGE = 150; // ... when the camera image strip covers the top of the view
const THRUST_ARROW_M = 0.8;  // arrow length (m) for a rotor carrying m*g/2
const STRIPE_BAND_PX = 10;   // height of the striped band on the ground surface
const SKY_RAY_M = 100;       // length of a FOV edge ray that never hits the ground
// Tailsitter wing drawing (body frame, m): chord along z_B, leading edge toward -z_B
const WING_LE = -0.07, WING_TE = 0.33, WING_THICKNESS = 0.3;  // thickness relative to chord, exaggerated
const AERO_ARROW_MAX_M = 3.0; // lift / drag arrows use the thrust scale, capped at this length

export class Renderer {
	constructor(canvas) {
		this.canvas = canvas;
		this.ctx = canvas.getContext('2d');
		this.followAircraft();
		this.zoom = 1;
		this.showRadar = true;
		this.readColors();
		const media = window.matchMedia('(prefers-color-scheme: dark)');
		media.addEventListener('change', () => this.readColors());
	}

	zoomBy(factor) {
		const zoom = Math.max(MIN_ZOOM, Math.min(MAX_ZOOM, this.zoom * factor));
		if (zoom === this.zoom) return;
		this.zoom = zoom;
		if (this.following) this.cam = null; // Reframe at the new scale before resuming camera smoothing.
	}

	panBy(dx, dy) {
		if (!this.cam || !this.ppm || (dx === 0 && dy === 0)) return;
		this.following = false;
		this.cam.x -= dx / this.ppm;
		this.cam.z -= dy / this.ppm;
	}

	followAircraft() {
		this.following = true;
		this.cam = null;
	}

	readColors() {
		const css = getComputedStyle(document.documentElement);
		const v = (name) => css.getPropertyValue(name).trim();
		this.colors = {
			sky: v('--sim-sky'),
			grid: v('--sim-grid'),
			gridMajor: v('--sim-grid-major'),
			label: v('--sim-label'),
			ground: v('--sim-ground'),
			groundLine: v('--sim-ground-line'),
			trail: v('--sim-trail'),
			target: v('--sim-target'),
			targetVector: v('--sim-target-vector'),
			body: v('--sim-body'),
			nose: v('--sim-nose'),
			thrust: v('--sim-thrust'),
			thrustNeg: v('--sim-thrust-neg'),
			setpoint: v('--sim-setpoint'),
			axisX: v('--sim-axis-x'),
			axisZ: v('--sim-axis-z'),
			stripeDark: v('--sim-stripe-dark'),
			stripeLight: v('--sim-stripe-light'),
			fov: v('--sim-fov'),
			ray: v('--sim-ray'),
			ghost: v('--sim-ghost'),
			wind: v('--sim-wind'),
			lift: v('--sim-lift'),
			drag: v('--sim-drag'),
			wing: v('--sim-wing'),
		};
	}

	resize() {
		const dpr = window.devicePixelRatio || 1;
		const rect = this.canvas.getBoundingClientRect();
		const w = Math.round(rect.width * dpr);
		const h = Math.round(rect.height * dpr);
		if (this.canvas.width !== w || this.canvas.height !== h) {
			this.canvas.width = w;
			this.canvas.height = h;
		}
		this.dpr = dpr;
		this.w = rect.width;
		this.h = rect.height;
		this.ppm = Math.min(DEFAULT_MAX_PX_PER_M, this.h / MIN_VIEW_HEIGHT_M) * this.zoom;
	}

	// Camera keeps the ground at the bottom while the drone fits, then follows it up
	updateCamera(q, topMargin) {
		const groundPinned = -(this.h / 2 - GROUND_MARGIN) / this.ppm;
		const droneAtTop = q.z + (this.h / 2 - topMargin) / this.ppm;
		const target = { x: q.x, z: Math.min(groundPinned, droneAtTop) };
		if (!this.cam) this.cam = { ...target };
		this.cam.x += (target.x - this.cam.x) * CAMERA_LAG;
		this.cam.z += (target.z - this.cam.z) * CAMERA_LAG;
	}

	frameOverview(left, right, ceiling, topMargin) {
		const side = Math.min(48, this.w * 0.15);
		const top = Math.min(topMargin, this.h * 0.45);
		const bottom = Math.min(GROUND_MARGIN, this.h * 0.2);
		const fit = Math.min((this.w - 2 * side) / (right - left), (this.h - top - bottom) / -ceiling);
		this.ppm = Math.min(this.ppm, fit * this.zoom);
		this.cam = { x: (left + right) / 2, z: ceiling / 2 + (bottom - top) / (2 * this.ppm) };
	}

	toScreen(x, z) {
		return [this.w / 2 + (x - this.cam.x) * this.ppm, this.h / 2 + (z - this.cam.z) * this.ppm];
	}

	// Body point (bx along x_B, bz along z_B) -> world, using R(theta) from chapter 1
	bodyToWorld(q, bx, bz) {
		const c = Math.cos(q.theta), s = Math.sin(q.theta);
		return [q.x + c * bx + s * bz, q.z - s * bx + c * bz];
	}

	draw(world, camera = null) {
		this.resize();
		if (this.w === 0 || this.h === 0) return;
		const q = world.quad;
		const target = world.target;
		const route = world.lessonRoute;
		if (this.following) {
			const topMargin = camera ? TOP_MARGIN_IMAGE : TOP_MARGIN;
			if (target) {
				// Chasing: the window slides with the pair instead of growing from x = 0
				const left = world.isPursuit ? Math.min(q.x, target.x) - 50 : Math.min(0, q.x, target.startX);
				this.frameOverview(left, Math.max(q.x, target.x),
					Math.min(q.z, target.z), topMargin);
			} else if (route) {
				this.frameOverview(Math.min(q.x, route[0][0]), Math.max(q.x, route.at(-1)[0]),
					Math.min(q.z, ...route.map(([, z]) => z)), topMargin);
			} else {
				this.updateCamera(q, topMargin);
			}
			this.followPpm = this.ppm / this.zoom;
		} else {
			// Preserve the scale at which the pilot started panning, including on mode changes.
			this.ppm = this.followPpm * this.zoom;
		}
		this.gridStep = 1;
		while (this.gridStep * this.ppm < 12) this.gridStep *= 5;
		const ctx = this.ctx;
		ctx.setTransform(this.dpr, 0, 0, this.dpr, 0, 0);
		ctx.fillStyle = this.colors.sky;
		ctx.fillRect(0, 0, this.w, this.h);
		this.drawGrid();
		this.drawGround();
		if (camera) this.drawStripes();
		this.drawXLabels();
		if (route) this.drawLessonRoute(route, world.pitchRamp.routePoint);
		this.drawTrail(world.trail);
		if (target) this.drawTarget(q, target);
		if (this.showRadar && world.radarActive) this.drawRadar(world.radar);
		if (camera) this.drawFov(q, camera);
		this.drawSetpoint(q);
		this.drawDrone(q);
		if ('alpha' in q) this.drawAeroForces(q);
		this.drawWind(q);
		if (camera?.estimate) this.drawEstimate(q, camera);
	}

	drawGrid() {
		const ctx = this.ctx;
		const step = this.gridStep, majorStep = step * 5;
		const halfW = this.w / 2 / this.ppm, halfH = this.h / 2 / this.ppm;
		const x0 = Math.floor((this.cam.x - halfW) / step) * step, x1 = this.cam.x + halfW;
		const z0 = Math.floor((this.cam.z - halfH) / step) * step, z1 = Math.min(0, this.cam.z + halfH);
		ctx.lineWidth = 1;
		ctx.font = '11px system-ui, sans-serif';
		ctx.fillStyle = this.colors.label;
		for (let x = x0; x <= x1; x += step) {
			const [sx] = this.toScreen(x, 0);
			ctx.strokeStyle = x % majorStep === 0 ? this.colors.gridMajor : this.colors.grid;
			ctx.beginPath();
			ctx.moveTo(Math.round(sx) + 0.5, 0);
			ctx.lineTo(Math.round(sx) + 0.5, this.h);
			ctx.stroke();
		}
		for (let z = z0; z <= z1; z += step) {
			const [, sy] = this.toScreen(0, z);
			ctx.strokeStyle = z % majorStep === 0 ? this.colors.gridMajor : this.colors.grid;
			ctx.beginPath();
			ctx.moveTo(0, Math.round(sy) + 0.5);
			ctx.lineTo(this.w, Math.round(sy) + 0.5);
			ctx.stroke();
			if (z % majorStep === 0 && z < 0) ctx.fillText(`h = ${-z} м`, 6, sy - 4);
		}
	}

	drawXLabels() {
		const ctx = this.ctx;
		const step = this.gridStep * 5;
		const halfW = this.w / 2 / this.ppm;
		ctx.font = '11px system-ui, sans-serif';
		ctx.fillStyle = this.colors.label;
		ctx.textAlign = 'center';
		for (let x = Math.ceil((this.cam.x - halfW) / step) * step; x <= this.cam.x + halfW; x += step) {
			const [sx, sy] = this.toScreen(x, 0);
			if (sx < 24 || sx > this.w - 24) continue;
			ctx.fillText(`x = ${x}`, sx, Math.min(sy + STRIPE_BAND_PX + 14, this.h - 4));
		}
		ctx.textAlign = 'start';
	}

	drawGround() {
		const ctx = this.ctx;
		const [, sy] = this.toScreen(0, 0);
		if (sy > this.h) return;
		ctx.fillStyle = this.colors.ground;
		ctx.fillRect(0, sy, this.w, this.h - sy);
		ctx.strokeStyle = this.colors.groundLine;
		ctx.lineWidth = 2;
		ctx.beginPath();
		ctx.moveTo(0, sy);
		ctx.lineTo(this.w, sy);
		ctx.stroke();
	}

	drawTrail(trail) {
		if (trail.length < 2) return;
		const ctx = this.ctx;
		ctx.strokeStyle = this.colors.trail;
		ctx.lineWidth = 1.5;
		ctx.beginPath();
		trail.forEach(([x, z], i) => {
			const [sx, sy] = this.toScreen(x, z);
			if (i === 0) ctx.moveTo(sx, sy); else ctx.lineTo(sx, sy);
		});
		ctx.stroke();
	}

	drawTarget(q, target) {
		const ctx = this.ctx;
		const [start, y] = this.toScreen(target.startX, target.z);
		const [x] = this.toScreen(target.x, target.z);
		ctx.strokeStyle = this.colors.target;
		ctx.lineWidth = 2;
		ctx.setLineDash([5, 4]);
		ctx.beginPath(); ctx.moveTo(start, y); ctx.lineTo(x, y); ctx.stroke();
		ctx.setLineDash([]);
		this.arrow(q.x, q.z, target.x, target.z, this.colors.targetVector, 2);
		ctx.strokeStyle = ctx.fillStyle = this.colors.target;
		ctx.beginPath(); ctx.arc(x, y, 5, 0, 2 * Math.PI); ctx.stroke();
		ctx.font = '12px system-ui, sans-serif';
		ctx.textAlign = 'right';
		ctx.fillText('Ціль', x - 8, y - 8);
		ctx.textAlign = 'start';
	}

	drawLessonRoute(route, point) {
		const ctx = this.ctx;
		const waypoints = route.map(([x, z]) => this.toScreen(x, z));
		ctx.strokeStyle = ctx.fillStyle = this.colors.setpoint;
		ctx.lineWidth = 1.5;
		ctx.setLineDash([5, 4]);
		ctx.beginPath();
		ctx.moveTo(...waypoints[0]);
		for (const waypoint of waypoints.slice(1)) ctx.lineTo(...waypoint);
		ctx.stroke();
		ctx.setLineDash([]);
		for (const [x, y] of waypoints) ctx.fillRect(x - 2, y - 2, 4, 4);
		if (point) {
			const [x, y] = this.toScreen(...point);
			ctx.beginPath(); ctx.arc(x, y, 6, 0, 2 * Math.PI); ctx.stroke();
		}
	}

	drawSetpoint(q) {
		const ctx = this.ctx;
		ctx.strokeStyle = this.colors.setpoint;
		ctx.fillStyle = this.colors.setpoint;
		ctx.lineWidth = 2;
		if (q.mode === 'position') {
			const [sx, sy] = this.toScreen(q.x_sp, q.z_sp);
			ctx.beginPath();
			ctx.arc(sx, sy, 8, 0, 2 * Math.PI);
			ctx.moveTo(sx - 14, sy); ctx.lineTo(sx + 14, sy);
			ctx.moveTo(sx, sy - 14); ctx.lineTo(sx, sy + 14);
			ctx.stroke();
		} else if (q.mode === 'velocity') {
			this.arrow(q.x, q.z, q.x + q.x_dot_sp, q.z + q.z_dot_sp, this.colors.setpoint, 2);
		} else if (q.mode === 'acceleration') {
			this.arrow(q.x, q.z, q.x + q.a_x_sp, q.z + q.a_z_sp, this.colors.setpoint, 2);
		} else if (q.mode === 'stab') {
			// dashed outline of the commanded attitude
			const ghost = { x: q.x, z: q.z, theta: q.theta_sp };
			const [ax, az] = this.bodyToWorld(ghost, -q.r * 1.3, 0);
			const [bx, bz] = this.bodyToWorld(ghost, q.r * 1.3, 0);
			const [sa, ta] = this.toScreen(ax, az), [sb, tb] = this.toScreen(bx, bz);
			ctx.setLineDash([5, 4]);
			ctx.beginPath(); ctx.moveTo(sa, ta); ctx.lineTo(sb, tb); ctx.stroke();
			ctx.setLineDash([]);
		}
	}

	// Wind: arrow upstream of the drone, length grows with the force
	drawWind(q) {
		const F = q.F_dist[0];
		if (Math.abs(F) < 0.05) return;
		const len = 0.6 + 0.5 * Math.min(Math.abs(F), 3);
		const dir = Math.sign(F);
		const y = q.z - 0.9;
		const x1 = q.x - dir * 1.0;
		const x0 = x1 - dir * len;
		this.arrow(x0, y, x1, y, this.colors.wind, 2);
		const [sx, sy] = this.toScreen(x0, y);
		this.ctx.fillStyle = this.colors.wind;
		this.ctx.font = '11px system-ui, sans-serif';
		this.ctx.textAlign = dir > 0 ? 'right' : 'left';
		this.ctx.fillText(`вітер ${Math.abs(F).toFixed(1)} Н`, sx - dir * 4, sy + 4);
		this.ctx.textAlign = 'start';
	}

	drawDrone(q) {
		const ctx = this.ctx;
		const c = this.colors;
		const r = q.r;
		const hover = q.m * q.g / 2;

		// body frame axes
		this.arrow(q.x, q.z, ...this.bodyToWorld(q, r + 0.4, 0), c.axisX, 1.5);
		this.arrow(q.x, q.z, ...this.bodyToWorld(q, 0, 0.6), c.axisZ, 1.5);

		// rotor thrust, along -z_B, length proportional to u_i
		for (const [bx, u] of [[r, q.u1], [-r, q.u2]]) {
			const len = THRUST_ARROW_M * u / hover;
			const base = this.bodyToWorld(q, bx, -0.12);
			const tip = this.bodyToWorld(q, bx, -0.12 - len);
			const saturated = q.u_max !== null && u >= q.u_max - 1e-6;
			if (Math.abs(len) > 0.02) this.arrow(...base, ...tip, u >= 0 && !saturated ? c.thrust : c.thrustNeg, 2.5);
		}

		if ('alpha' in q) this.drawWings(q);

		// arm
		const [lx, lz] = this.toScreen(...this.bodyToWorld(q, -r, 0));
		const [rx, rz] = this.toScreen(...this.bodyToWorld(q, r, 0));
		ctx.strokeStyle = c.body;
		ctx.lineWidth = 5;
		ctx.lineCap = 'round';
		ctx.beginPath(); ctx.moveTo(lx, lz); ctx.lineTo(rx, rz); ctx.stroke();

		// rotors (short bars above each motor)
		ctx.lineWidth = 3;
		for (const bx of [r, -r]) {
			const [p1x, p1z] = this.toScreen(...this.bodyToWorld(q, bx - 0.18, -0.12));
			const [p2x, p2z] = this.toScreen(...this.bodyToWorld(q, bx + 0.18, -0.12));
			const [mx, mz] = this.toScreen(...this.bodyToWorld(q, bx, 0));
			const [tx, tz] = this.toScreen(...this.bodyToWorld(q, bx, -0.12));
			ctx.beginPath(); ctx.moveTo(mx, mz); ctx.lineTo(tx, tz); ctx.stroke();
			ctx.beginPath(); ctx.moveTo(p1x, p1z); ctx.lineTo(p2x, p2z); ctx.stroke();
		}
		ctx.lineCap = 'butt';

		// nose marker on the front rotor (u1)
		const [nx, nz] = this.toScreen(...this.bodyToWorld(q, r, 0));
		ctx.fillStyle = c.nose;
		ctx.beginPath(); ctx.arc(nx, nz, 4.5, 0, 2 * Math.PI); ctx.fill();
	}

	// Tailsitter: two symmetric airfoils (a biplane), one behind each rotor
	drawWings(q) {
		const ctx = this.ctx;
		const chord = WING_TE - WING_LE;
		const N = 16;
		ctx.fillStyle = this.colors.wing;
		ctx.strokeStyle = this.colors.body;
		ctx.lineWidth = 1.5;
		for (const bx of [q.r, -q.r]) {
			const upper = [], lower = [];
			for (let i = 0; i <= N; i++) {
				const t = (i / N) ** 2; // denser near the leading edge
				// NACA 4-digit thickness distribution
				const yt = 5 * WING_THICKNESS * chord *
					(0.2969 * Math.sqrt(t) - 0.126 * t - 0.3516 * t ** 2 + 0.2843 * t ** 3 - 0.1036 * t ** 4);
				const bz = WING_LE + t * chord;
				upper.push(this.toScreen(...this.bodyToWorld(q, bx + yt, bz)));
				lower.push(this.toScreen(...this.bodyToWorld(q, bx - yt, bz)));
			}
			ctx.beginPath();
			upper.forEach(([sx, sy], i) => (i === 0 ? ctx.moveTo(sx, sy) : ctx.lineTo(sx, sy)));
			lower.reverse().forEach(([sx, sy]) => ctx.lineTo(sx, sy));
			ctx.closePath();
			ctx.fill();
			ctx.stroke();
		}
	}

	// Tailsitter: lift (across the airflow) and drag (against it) at the CoM
	drawAeroForces(q) {
		if (q.airspeed < 0.5) return;
		const scale = THRUST_ARROW_M / (q.m * q.g / 2); // m per N, same as the rotor arrows
		const ex = q.x_dot / q.airspeed, ez = q.z_dot / q.airspeed;
		const len = (F) => Math.sign(F) * Math.min(Math.abs(F) * scale, AERO_ARROW_MAX_M);
		const l = len(q.L), d = len(q.D);
		this.arrow(q.x, q.z, q.x + l * ez, q.z - l * ex, this.colors.lift, 2.5);
		this.arrow(q.x, q.z, q.x - d * ex, q.z - d * ez, this.colors.drag, 2.5);
	}

	drawStripes() {
		const ctx = this.ctx;
		const [, sy] = this.toScreen(0, 0);
		if (sy > this.h) return;
		const halfW = this.w / 2 / this.ppm;
		const k0 = Math.floor((this.cam.x - halfW) / STRIPE), k1 = Math.ceil((this.cam.x + halfW) / STRIPE);
		for (let k = k0; k <= k1; k++) {
			const [sa] = this.toScreen(k * STRIPE, 0), [sb] = this.toScreen((k + 1) * STRIPE, 0);
			ctx.fillStyle = stripeAt((k + 0.5) * STRIPE) ? this.colors.stripeLight : this.colors.stripeDark;
			ctx.fillRect(sa, sy, sb - sa + 0.5, STRIPE_BAND_PX);
		}
	}

	// Field-of-view wedge and rays to the landmarks the camera sees
	drawFov(q, camera) {
		const ctx = this.ctx;
		const edge = (u) => {
			const hit = camera.groundHit(u, q);
			if (hit !== null) return [hit, 0];
			const c = Math.cos(q.theta), s = Math.sin(q.theta);
			const bx = u / camera.f, n = Math.hypot(bx, 1);
			return [q.x + (c * bx + s) / n * SKY_RAY_M, q.z + (-s * bx + c) / n * SKY_RAY_M];
		};
		const [ox, oz] = this.toScreen(q.x, q.z);
		const [ax, az] = this.toScreen(...edge(-IMAGE_WIDTH / 2));
		const [bx, bz] = this.toScreen(...edge(IMAGE_WIDTH / 2));
		ctx.fillStyle = this.colors.fov;
		ctx.beginPath(); ctx.moveTo(ox, oz); ctx.lineTo(ax, az); ctx.lineTo(bx, bz); ctx.closePath(); ctx.fill();

		ctx.strokeStyle = this.colors.ray;
		ctx.fillStyle = this.colors.ray;
		ctx.lineWidth = 1;
		for (const lx of camera.landmarks) {
			const [sx, sy] = this.toScreen(lx, 0);
			ctx.beginPath(); ctx.moveTo(ox, oz); ctx.lineTo(sx, sy); ctx.stroke();
			ctx.beginPath(); ctx.arc(sx, sy, 3, 0, 2 * Math.PI); ctx.fill();
		}
	}

	// Estimated pose as a ghost drone, with the 2-sigma ellipse of (x, z)
	drawEstimate(q, camera) {
		const ctx = this.ctx;
		const [x, z, theta] = camera.estimate;
		const ghost = { x, z, theta };
		ctx.strokeStyle = this.colors.ghost;
		ctx.fillStyle = this.colors.ghost;

		if (camera.cov) {
			ctx.lineWidth = 1;
			this.ellipsePath(x, z, camera.cov);
			ctx.stroke();
		}

		const [lx, lz] = this.toScreen(...this.bodyToWorld(ghost, -q.r, 0));
		const [rx, rz] = this.toScreen(...this.bodyToWorld(ghost, q.r, 0));
		ctx.lineWidth = 3;
		ctx.setLineDash([6, 4]);
		ctx.beginPath(); ctx.moveTo(lx, lz); ctx.lineTo(rx, rz); ctx.stroke();
		ctx.setLineDash([]);
		ctx.beginPath(); ctx.arc(rx, rz, 3.5, 0, 2 * Math.PI); ctx.fill();
	}

	// Path of the k-sigma ellipse of the 2x2 (x, z) block of cov, centred at (x, z)
	ellipsePath(x, z, cov, k = 2) {
		const [[a, b], [, d]] = [cov[0].slice(0, 2), cov[1].slice(0, 2)];
		const tr = (a + d) / 2, det = Math.sqrt(((a - d) / 2) ** 2 + b * b);
		const l1 = tr + det, l2 = Math.max(tr - det, 0);
		const angle = Math.atan2(l1 - a, b || 1e-12);
		const [cx, cz] = this.toScreen(x, z);
		this.ctx.beginPath();
		this.ctx.ellipse(cx, cz, Math.max(k * Math.sqrt(l1) * this.ppm, 1), Math.max(k * Math.sqrt(l2) * this.ppm, 1),
			angle, 0, 2 * Math.PI);
	}

	// Ground radar: station, beams to the last measurements and their 2-sigma ellipses
	drawRadar(radar) {
		const ctx = this.ctx;
		const [rx, ry] = this.toScreen(RADAR.x, RADAR.z);
		ctx.fillStyle = ctx.strokeStyle = this.colors.label;
		ctx.lineWidth = 1.5;
		ctx.beginPath(); ctx.moveTo(rx - 7, ry); ctx.lineTo(rx, ry - 12); ctx.lineTo(rx + 7, ry); ctx.closePath(); ctx.fill();
		ctx.font = '11px system-ui, sans-serif';
		ctx.textAlign = 'center';
		ctx.fillText('Радар', rx, ry - 16);
		ctx.textAlign = 'start';
		const shown = [[radar.aircraft, this.colors.body], [radar.target, this.colors.target]];
		for (const [m, color] of shown) {
			if (!m) continue;
			const [mx, my] = this.toScreen(m.x, m.z);
			ctx.strokeStyle = this.colors.label;
			ctx.lineWidth = 1;
			ctx.globalAlpha = 0.5;
			ctx.setLineDash([2, 4]);
			ctx.beginPath(); ctx.moveTo(rx, ry - 12); ctx.lineTo(mx, my); ctx.stroke();
			ctx.setLineDash([]);
			ctx.fillStyle = ctx.strokeStyle = color;
			ctx.globalAlpha = 0.15;
			this.ellipsePath(m.x, m.z, m.cov);
			ctx.fill();
			ctx.globalAlpha = 1;
			ctx.lineWidth = 1.5;
			ctx.stroke();
			ctx.beginPath();
			ctx.moveTo(mx - 4, my - 4); ctx.lineTo(mx + 4, my + 4);
			ctx.moveTo(mx - 4, my + 4); ctx.lineTo(mx + 4, my - 4);
			ctx.stroke();
		}
	}

	arrow(x0, z0, x1, z1, color, width) {
		const ctx = this.ctx;
		const [a, b] = this.toScreen(x0, z0);
		const [c, d] = this.toScreen(x1, z1);
		const len = Math.hypot(c - a, d - b);
		if (len < 2) return;
		const ux = (c - a) / len, uy = (d - b) / len;
		const head = Math.min(9, len * 0.4);
		ctx.strokeStyle = color;
		ctx.fillStyle = color;
		ctx.lineWidth = width;
		ctx.beginPath(); ctx.moveTo(a, b); ctx.lineTo(c - ux * head * 0.8, d - uy * head * 0.8); ctx.stroke();
		ctx.beginPath();
		ctx.moveTo(c, d);
		ctx.lineTo(c - ux * head - uy * head * 0.5, d - uy * head + ux * head * 0.5);
		ctx.lineTo(c - ux * head + uy * head * 0.5, d - uy * head - ux * head * 0.5);
		ctx.closePath();
		ctx.fill();
	}
}

// The camera's 1D image: one row of pixels, stripes as the camera sees them,
// measured landmark edges (ticks) and edges re-projected from the estimate (dots).
export class ImageView {
	constructor(canvas) {
		this.canvas = canvas;
		this.ctx = canvas.getContext('2d');
		this.readColors();
		window.matchMedia('(prefers-color-scheme: dark)').addEventListener('change', () => this.readColors());
	}

	readColors() {
		const css = getComputedStyle(document.documentElement);
		const v = (name) => css.getPropertyValue(name).trim();
		this.colors = {
			sky: v('--sim-image-sky'),
			dark: v('--sim-stripe-dark'),
			light: v('--sim-stripe-light'),
			measured: v('--sim-ray'),
			predicted: v('--sim-ghost'),
			centre: v('--sim-axis-z'),
		};
	}

	draw(quad, camera) {
		const dpr = window.devicePixelRatio || 1;
		const rect = this.canvas.getBoundingClientRect();
		if (this.canvas.width !== Math.round(rect.width * dpr)) this.canvas.width = Math.round(rect.width * dpr);
		if (this.canvas.height !== Math.round(rect.height * dpr)) this.canvas.height = Math.round(rect.height * dpr);
		const ctx = this.ctx, w = rect.width, h = rect.height;
		ctx.setTransform(dpr, 0, 0, dpr, 0, 0);
		ctx.clearRect(0, 0, w, h);
		const toU = (px) => (px / w - 0.5) * IMAGE_WIDTH;
		const toPx = (u) => (u / IMAGE_WIDTH + 0.5) * w;

		const band = h - 14;
		for (let px = 0; px < w; px += 1) {
			const hit = camera.groundHit(toU(px + 0.5), quad);
			ctx.fillStyle = hit === null ? this.colors.sky : (stripeAt(hit) ? this.colors.light : this.colors.dark);
			ctx.fillRect(px, 0, 1, band);
		}

		ctx.strokeStyle = this.colors.centre;
		ctx.lineWidth = 1;
		ctx.setLineDash([3, 3]);
		ctx.beginPath(); ctx.moveTo(w / 2 + 0.5, 0); ctx.lineTo(w / 2 + 0.5, band); ctx.stroke();
		ctx.setLineDash([]);

		ctx.fillStyle = this.colors.measured;
		for (const u of camera.measured) ctx.fillRect(toPx(u) - 1, band, 2, 14);

		if (camera.estimate) {
			const [x, z, theta] = camera.estimate;
			ctx.fillStyle = this.colors.predicted;
			for (const lx of camera.landmarks) {
				ctx.beginPath();
				ctx.arc(toPx(project(lx, x, z, theta, camera.f)), band + 7, 3, 0, 2 * Math.PI);
				ctx.fill();
			}
		}
	}
}
