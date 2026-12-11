// UI glue: keyboard, touch pad, mode buttons, readouts, animation loop.

import { MODES } from './quad2d.js';
import { World, VEHICLES, TRANSITION_SPEED, MAX_PITCH_RAMP_SPEED, PURSUIT_TARGET } from './world.js';
import { Renderer, ImageView } from './render.js';
import { Camera } from './vision.js';

const MODE_INFO = {
	crash: {
		label: 'Crash',
		help: '↑/↓ — тяга T, ←/→ — момент M<sub>y</sub>. Без зворотного зв\'язку.',
	},
	acro: {
		label: 'Acro',
		help: '↑/↓ — тяга T, ←/→ — кутова швидкість θ̇<sub>sp</sub>.',
	},
	stab: {
		label: 'Stab',
		help: '↑/↓ — тяга T, ←/→ — кут нахилу θ<sub>sp</sub>.',
	},
	acceleration: {
		label: 'Accel',
		help: '←/→ — a<sub>x,sp</sub>, ↑/↓ — a<sub>z,sp</sub> (вгору = −z).',
	},
	velocity: {
		label: 'Velocity',
		help: '←/→ — ẋ<sub>sp</sub>, ↑/↓ — ż<sub>sp</sub> (вгору = −z).',
	},
	position: {
		label: 'Position',
		help: 'Стрілки переміщують цільову точку на 1 м.',
	},
};

const KEY_DIRS = {
	ArrowLeft: [-1, 0], KeyA: [-1, 0],
	ArrowRight: [1, 0], KeyD: [1, 0],
	ArrowUp: [0, -1], KeyW: [0, -1],
	ArrowDown: [0, 1], KeyS: [0, 1],
};

const PITCH_RAMP_STATUS = {
	climb: 'Вертикальний набір висоти',
	ramp: 'Поворот на 90° за 2 с',
	cruise: 'Утримання висоти 100 м',
};

const ROUTE_STATUS = {
	waypoint: 'Політ до наступної точки маршруту',
	'pure-pursuit': 'Політ за маршрутом з випередженням',
};

const PURSUIT_STATUS = {
	'target-direct': 'Пряме наведення: поздовжня вісь на ціль, швидкість відстає на кут атаки',
	'target-pure': 'Pure pursuit: вектор швидкості на ціль',
	'target-arc': 'Pure pursuit дугою: a = 2V² sin η / R',
	'target-pn': 'Пропорційне наведення: a = 3V·dλ/dt, лінія візування не обертається',
};

const params = new URLSearchParams(location.search);
const world = new World(params.get('vehicle') in VEHICLES ? params.get('vehicle') : 'quad');
const renderer = new Renderer(document.getElementById('view'));
const camera = new Camera();
const imageView = new ImageView(document.getElementById('image'));
let paused = false;
let visionOn = false;

if (MODES.includes(params.get('mode'))) world.setMode(params.get('mode'));

// --- view controls ---
const stage = document.querySelector('.stage');
stage.addEventListener('wheel', (e) => {
	const { deltaMode, deltaY } = e;
	if (deltaY === 0 || e.ctrlKey || e.metaKey) return;
	e.preventDefault();
	let pixels = deltaY;
	if (deltaMode === WheelEvent.DOM_DELTA_LINE) pixels *= 16;
	if (deltaMode === WheelEvent.DOM_DELTA_PAGE) pixels *= e.currentTarget.clientHeight;
	renderer.zoomBy(Math.exp(-pixels / 500));
}, { passive: false });

let panDrag = null;
stage.addEventListener('pointerdown', (e) => {
	if (e.button !== 1 || panDrag) return;
	e.preventDefault();
	stage.setPointerCapture(e.pointerId);
	panDrag = { pointerId: e.pointerId, x: e.clientX, y: e.clientY };
	stage.classList.add('panning');
});
stage.addEventListener('pointermove', (e) => {
	if (panDrag?.pointerId !== e.pointerId) return;
	if (!(e.buttons & 4)) {
		stage.releasePointerCapture(e.pointerId);
		return;
	}
	renderer.panBy(e.clientX - panDrag.x, e.clientY - panDrag.y);
	panDrag.x = e.clientX;
	panDrag.y = e.clientY;
});
stage.addEventListener('lostpointercapture', (e) => {
	if (panDrag?.pointerId !== e.pointerId) return;
	panDrag = null;
	stage.classList.remove('panning');
});
stage.addEventListener('auxclick', (e) => {
	if (e.button === 1) e.preventDefault();
});

// --- mode buttons ---
const modeBar = document.getElementById('modes');
for (const [i, mode] of MODES.entries()) {
	const b = document.createElement('button');
	b.type = 'button';
	b.dataset.mode = mode;
	b.innerHTML = `<span class="key">${i + 1}</span>${MODE_INFO[mode].label}`;
	b.addEventListener('click', () => { world.setMode(mode); b.blur(); });
	modeBar.appendChild(b);
}

// --- keyboard ---
window.addEventListener('keydown', (e) => {
	if (e.ctrlKey || e.metaKey || e.altKey) return;
	const dir = KEY_DIRS[e.code];
	if (dir) {
		world.input(...dir);
	} else if (/^Digit[1-6]$/.test(e.code)) {
		world.setMode(MODES[Number(e.code.slice(5)) - 1]);
	} else if (e.code === 'KeyM') {
		world.cycleMode();
	} else if (e.code === 'KeyV') {
		setVehicle(world.isTailsitter ? 'quad' : 'tailsitter');
	} else if (e.code === 'KeyT') {
		if (world.isTailsitter) world.toggleTransition();
	} else if (e.code === 'KeyR') {
		resetAll();
	} else if (e.code === 'Space') {
		world.neutral();
	} else if (e.code === 'KeyP') {
		paused = !paused;
	} else {
		return;
	}
	e.preventDefault();
});

// --- touch / mouse pad: repeat while held ---
for (const btn of document.querySelectorAll('[data-dir]')) {
	const [dx, dz] = btn.dataset.dir.split(',').map(Number);
	let timer = null;
	const stop = () => { clearInterval(timer); timer = null; };
	btn.addEventListener('pointerdown', (e) => {
		e.preventDefault();
		world.input(dx, dz);
		stop();
		timer = setInterval(() => world.input(dx, dz), 120);
	});
	for (const ev of ['pointerup', 'pointerleave', 'pointercancel']) btn.addEventListener(ev, stop);
}
document.getElementById('btn-reset').addEventListener('click', (e) => { resetAll(); e.currentTarget.blur(); });
document.getElementById('btn-neutral').addEventListener('click', (e) => { world.neutral(); e.currentTarget.blur(); });
document.getElementById('btn-transition').addEventListener('click', (e) => { world.toggleTransition(); e.currentTarget.blur(); });
document.getElementById('btn-pitch-ramp').addEventListener('click', (e) => {
	world.startPitchRamp();
	applySettings();
	camera.reset();
	renderer.followAircraft();
	paused = false;
	e.currentTarget.blur();
});
document.getElementById('btn-pause').addEventListener('click', (e) => { paused = !paused; e.currentTarget.blur(); });

function resetAll() {
	world.reset();
	camera.reset();
	renderer.followAircraft();
	applySettings();
}

// --- camera controls ---
const $ = (id) => document.getElementById(id);

$('pitch-ramp-guidance').value = world.pitchRampGuidance;
$('target-direction').value = String(world.targetDirection);
$('target-direction').addEventListener('change', (e) => {
	world.targetDirection = Number(e.target.value);
	e.target.blur();
});

function showTargetSliders() {
	const targetMode = world.pitchRampGuidance.startsWith('target-');
	for (const el of document.querySelectorAll('.target-only')) el.hidden = !world.isTailsitter || !targetMode;
}
$('pitch-ramp-guidance').addEventListener('change', (e) => {
	world.pitchRampGuidance = e.target.value;
	showTargetSliders();
	e.target.blur();
});

function setVision(on) {
	visionOn = on;
	$('vision-on').checked = on;
	$('vision-panel').hidden = !on;
	$('image-strip').hidden = !on;
	camera.reset();
}
$('vision-on').addEventListener('change', (e) => { setVision(e.target.checked); e.target.blur(); });

function bindSlider(id, key, format) {
	const input = $(id), out = $(id + '-out');
	input.value = camera[key];
	out.textContent = format(camera[key]);
	input.addEventListener('input', () => {
		camera[key] = Number(input.value);
		out.textContent = format(camera[key]);
	});
	input.addEventListener('change', () => input.blur());
}
bindSlider('fov', 'fovDeg', (v) => `${v}°`);
bindSlider('noise', 'noisePx', (v) => v.toFixed(1));
setVision(params.get('vision') === 'on');

// --- disturbances, motors, gains ---
// Kept here (not in Quad2D) because quad.reset() restores the defaults.
// The tailsitter needs a faster attitude loop (chapter 7)
const DEFAULT_GAINS = {
	quad: { K_p_theta_dot: 0.2, K_p_theta: 2.0, k_p_v: 1.0, k_p_x: 0.3, k_p_z: 0.5 },
	tailsitter: { K_p_theta_dot: 0.6, K_p_theta: 6.0, k_p_v: 1.0, k_p_x: 0.3, k_p_z: 0.5 },
};
const settings = {
	wind: Number(params.get('wind')) || 0,
	k_i_v: Number(params.get('ki')) || 0,
	motors: params.get('motors') === 'on',
	tilt: params.get('tilt') === 'on',
	aeroComp: params.get('aero') !== 'off',
	gains: { ...DEFAULT_GAINS[world.vehicle] },
};

function applySettings() {
	const q = world.quad;
	q.F_dist = [settings.wind, 0];
	q.k_i_v = settings.k_i_v;
	if (settings.k_i_v === 0) q.a_int = [0, 0];
	q.u_max = settings.motors ? q.m * q.g : null;
	q.motor_tau = settings.motors ? 0.05 : 0;
	q.theta_max = settings.tilt ? Math.PI / 6 : null;
	if (world.isTailsitter) q.aero_comp = settings.aeroComp;
	Object.assign(q, settings.gains);
}

function bindSetting(id, get, set, format) {
	const input = $(id), out = $(id + '-out');
	const show = () => { input.value = get(); out.textContent = format(get()); };
	input.addEventListener('input', () => { set(Number(input.value)); out.textContent = format(get()); applySettings(); });
	input.addEventListener('change', () => input.blur());
	show();
	return show;
}
$('pitch-ramp-speed').min = TRANSITION_SPEED;
$('pitch-ramp-speed').max = MAX_PITCH_RAMP_SPEED;
bindSetting('pitch-ramp-speed', () => world.pitchRampCruiseSpeed,
	(v) => world.setPitchRampCruiseSpeed(v), (v) => `${v} м/с`);
for (const [id, lo, hi] of [['target-x', 'minStartX', 'maxStartX'], ['target-height', 'minHeight', 'maxHeight'],
	['target-speed', 'minSpeed', 'maxSpeed']]) {
	$(id).min = PURSUIT_TARGET[lo];
	$(id).max = PURSUIT_TARGET[hi];
}
bindSetting('target-x', () => world.targetStartX, (v) => world.setTargetStartX(v), (v) => `${v} м`);
bindSetting('target-height', () => world.targetHeight, (v) => world.setTargetHeight(v), (v) => `${v} м`);
bindSetting('target-speed', () => world.targetSpeed, (v) => world.setTargetSpeed(v), (v) => `${v} м/с`);
bindSetting('radar-sigma-r', () => world.radar.sigmaR, (v) => { world.radar.sigmaR = v; }, (v) => `${v} м`);
bindSetting('radar-sigma-beta', () => world.radar.sigmaBetaDeg, (v) => { world.radar.sigmaBetaDeg = v; }, (v) => `${v.toFixed(2)}°`);
$('radar-on').checked = renderer.showRadar;
$('radar-on').addEventListener('change', (e) => { renderer.showRadar = e.target.checked; e.target.blur(); });
$('radar-guidance').checked = world.radarGuidance;
$('radar-guidance').addEventListener('change', (e) => { world.radarGuidance = e.target.checked; e.target.blur(); });
bindSetting('wind', () => settings.wind, (v) => { settings.wind = v; }, (v) => v.toFixed(1));
bindSetting('ki', () => settings.k_i_v, (v) => { settings.k_i_v = v; }, (v) => v.toFixed(2));
const gainSliders = [
	['g-kw', 'K_p_theta_dot'], ['g-kth', 'K_p_theta'], ['g-kv', 'k_p_v'], ['g-kx', 'k_p_x'], ['g-kz', 'k_p_z'],
].map(([id, key]) => bindSetting(id, () => settings.gains[key], (v) => { settings.gains[key] = v; }, (v) => v.toFixed(2)));
$('btn-gains').addEventListener('click', (e) => {
	settings.gains = { ...DEFAULT_GAINS[world.vehicle] };
	gainSliders.forEach((show) => show());
	applySettings();
	e.currentTarget.blur();
});
for (const [id, key] of [['motors', 'motors'], ['tilt', 'tilt'], ['aero-comp', 'aeroComp']]) {
	$(id).checked = settings[key];
	$(id).addEventListener('change', (e) => { settings[key] = e.target.checked; applySettings(); e.target.blur(); });
}
applySettings();

// --- vehicle ---
const vehicleBar = $('vehicles');
for (const b of vehicleBar.children) {
	b.addEventListener('click', () => { setVehicle(b.dataset.vehicle); b.blur(); });
}

function setVehicle(vehicle) {
	world.setVehicle(vehicle);
	camera.reset();
	renderer.followAircraft();
	settings.gains = { ...DEFAULT_GAINS[world.vehicle] };
	gainSliders.forEach((show) => show());
	applySettings();
	showVehicle();
}

function showVehicle() {
	const ts = world.isTailsitter;
	for (const b of vehicleBar.children) b.classList.toggle('active', b.dataset.vehicle === world.vehicle);
	for (const el of document.querySelectorAll('.ts-only')) el.hidden = !ts;
	for (const el of document.querySelectorAll('.quad-only')) el.hidden = ts;
	$('title').textContent = ts ? 'Плоский tailsitter' : 'Плоский квадрокоптер';
	showTargetSliders();
}
showVehicle();

// --- readouts ---
const fmt = (v, d = 2) => (Math.abs(v) < 0.5 * 10 ** -d ? 0 : v).toFixed(d);
const deg = (rad) => fmt(rad * 180 / Math.PI, 1) + '°';

function setpointText(q) {
	switch (q.mode) {
		case 'crash': return `T = ${fmt(q.T_z_sp)} Н, M<sub>y</sub> = ${fmt(q.M_y_sp, 3)} Н·м`;
		case 'acro': return `T = ${fmt(q.T_z_sp)} Н, θ̇<sub>sp</sub> = ${fmt(q.theta_dot_sp)} рад/с`;
		case 'stab': return `T = ${fmt(q.T_z_sp)} Н, θ<sub>sp</sub> = ${deg(q.theta_sp)}`;
		case 'acceleration': return `a<sub>sp</sub> = (${fmt(q.a_x_sp)}, ${fmt(q.a_z_sp)}) м/с²`;
		case 'velocity': return `v<sub>sp</sub> = (${fmt(q.x_dot_sp)}, ${fmt(q.z_dot_sp)}) м/с`;
		case 'position': return `p<sub>sp</sub> = (${fmt(q.x_sp, 1)}, ${fmt(q.z_sp, 1)}) м`;
	}
}

let lastMode = null;
function updatePanel() {
	const q = world.quad;
	if (q.mode !== lastMode) {
		lastMode = q.mode;
		for (const b of modeBar.children) b.classList.toggle('active', b.dataset.mode === q.mode);
		$('help').innerHTML = MODE_INFO[q.mode].help;
	}
	$('setpoint').innerHTML = setpointText(q);
	$('r-t').textContent = fmt(world.t, 1) + ' с';
	$('r-pos').textContent = `${fmt(q.x)}, ${fmt(q.z)} м`;
	$('r-h').textContent = fmt(-q.z) + ' м';
	const target = world.target;
	$('target-vector-row').hidden = !target;
	if (target) $('r-target-vector').textContent = `${fmt(target.x - q.x)}, ${fmt(target.z - q.z)} м`;
	const pursuit = world.pitchRamp?.pursuit;
	$('pursuit-row').hidden = !pursuit;
	if (pursuit) $('r-pursuit').textContent = `${fmt(pursuit.R)} м, ${deg(pursuit.eta)}`;
	const seen = world.radarActive && target ? world.radar.target : null;
	$('radar-row').hidden = !seen;
	if (seen) {
		const cross = 2 * seen.R * world.radar.sigmaBetaDeg * Math.PI / 180;
		$('r-radar').textContent = `${fmt(Math.hypot(seen.x - target.x, seen.z - target.z), 1)} м, ${fmt(cross, 1)} м`;
	}
	$('r-vel').textContent = `${fmt(q.x_dot)}, ${fmt(q.z_dot)} м/с`;
	$('r-theta').textContent = deg(q.theta);
	$('r-thetadot').textContent = fmt(q.theta_dot) + ' рад/с';
	$('r-u').textContent = `${fmt(q.u1)}, ${fmt(q.u2)} Н`;
	const saturated = q.u_max !== null && Math.max(q.u1, q.u2) >= q.u_max - 1e-6;
	$('r-u').classList.toggle('warn', q.u1 < 0 || q.u2 < 0 || saturated);
	$('r-int').textContent = `${fmt(q.a_int[0])}, ${fmt(q.a_int[1])} м/с²`;
	if (world.isTailsitter) {
		$('r-v').textContent = fmt(q.airspeed, 1) + ' м/с';
		$('r-alpha').textContent = deg(q.alpha);
		$('r-alpha').classList.toggle('warn', q.airspeed > 1 && Math.abs(q.alpha) > q.alpha_stall);
		$('r-ld').textContent = `${fmt(q.L, 1)}, ${fmt(q.D, 1)} Н`;
		$('r-ma').textContent = fmt(q.M_a, 3) + ' Н·м';
		$('btn-transition-label').textContent = world.isCruising ? 'Повернутися до зависання' : 'Перехід у горизонтальний політ';
	}
	const rampStatus = $('pitch-ramp-status');
	const ramp = world.pitchRamp;
	let status = ramp ? PITCH_RAMP_STATUS[ramp.phase] : '';
	if (ramp?.routePoint) status = ROUTE_STATUS[ramp.guidance];
	if (ramp?.pursuit) {
		status = PURSUIT_STATUS[ramp.guidance];
		const vx = world.targetMotion.vx;
		if (vx < 0 && ramp.guidance === 'target-pn') status = 'Демонстрація насичення PN: a = 3V·dλ/dt зростає як 1/R² і впирається в a_max = 4 м/с²';
		if (ramp.passZ !== null) status = 'Ціль пролетіла повз: горизонтальний політ на висоті прольоту';
		else if (vx > 0 && world.pitchRampCruiseSpeed <= vx) status += '. Апарат не швидший за ціль: збільште крейсерську швидкість';
	}
	if (rampStatus.textContent !== status) rampStatus.textContent = status;
	rampStatus.hidden = !ramp;
	const banner = $('banner');
	banner.hidden = !(world.crashed || paused);
	banner.textContent = world.crashed ? 'Аварія! Натисніть R, щоб почати знову' : 'Пауза (P)';
	banner.classList.toggle('crash', world.crashed);
	if (visionOn) updateVisionPanel(q);
}

function updateVisionPanel(q) {
	$('v-n').textContent = camera.landmarks.length;
	const est = camera.estimate;
	if (!est) {
		for (const id of ['v-pos', 'v-theta', 'v-err', 'v-err-theta', 'v-sd', 'v-sd-theta', 'v-corr']) $(id).textContent = '—';
		$('v-n').textContent += camera.landmarks.length < 3 ? ' (потрібно ≥ 3)' : '';
		return;
	}
	$('v-pos').textContent = `${fmt(est[0])}, ${fmt(est[1])} м`;
	$('v-theta').textContent = deg(est[2]);
	$('v-err').textContent = `${fmt((est[0] - q.x) * 100, 1)}, ${fmt((est[1] - q.z) * 100, 1)} см`;
	$('v-err-theta').textContent = deg(est[2] - q.theta);
	if (camera.cov) {
		const sd = [0, 1, 2].map((i) => Math.sqrt(Math.max(camera.cov[i][i], 0)));
		$('v-sd').textContent = `${fmt(sd[0] * 100, 1)}, ${fmt(sd[1] * 100, 1)} см`;
		$('v-sd-theta').textContent = deg(sd[2]);
		$('v-corr').textContent = sd[0] > 0 && sd[2] > 0 ? fmt(camera.cov[0][2] / (sd[0] * sd[2]), 3) : '—';
	}
}

// --- loop ---
let prev = performance.now();
function frame(now) {
	const elapsed = (now - prev) / 1000;
	prev = now;
	if (!paused) {
		world.advance(elapsed);
		if (visionOn) camera.update(world.quad, world.t);
	}
	renderer.draw(world, visionOn ? camera : null);
	if (visionOn) imageView.draw(world.quad, camera);
	updatePanel();
	requestAnimationFrame(frame);
}
requestAnimationFrame(frame);
