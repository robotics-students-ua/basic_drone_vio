"""
Chapter 8: guidance laws for a moving target.

The tailsitter from chapter 7 launches vertically, turns to wing-borne flight
at 100 m and then chases a target flying level toward +x. Guidance laws from
pursuit.py are compared: direct (attitude) pursuit, pure (velocity) pursuit,
pure pursuit implemented by curvature (Coulter's arc) and proportional
navigation.

Figures are saved to chapters/figures/ (used by chapters/08_guidance.qmd).
Run:  python3 5.pursuit.py [--target-dir 1] [--target-x 20] [--target-height 150] [--target-speed 20] [--cruise-speed 30] [--no-show]
"""
import argparse
import importlib.util
import os

import matplotlib.pyplot as plt
import numpy as np

from pursuit import K_R, R_MIN, R_STANDOFF

HERE = os.path.dirname(os.path.abspath(__file__))
FIG_DIR = os.path.join(HERE, 'chapters', 'figures')

# The chapter 7 script name starts with a digit, so it is loaded by path.
_spec = importlib.util.spec_from_file_location('tailsitter_transition', os.path.join(HERE, '4.tailsitter_transition.py'))
ch7 = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(ch7)

NAMES = {'direct': 'Пряме наведення (вісь на ціль)', 'pure': 'Pure pursuit (швидкість на ціль)',
		 'arc': 'Pure pursuit дугою', 'pn': 'Пропорційне наведення'}
COLORS = {'direct': 'C2', 'pure': 'C0', 'arc': 'C1', 'pn': 'C3'}
TARGET_COLOR = '#8e4496'
T_SIM = 90.0
CATCH_MARGIN = 5.0  # m, "caught" means R <= R_STANDOFF + CATCH_MARGIN
K_V = 1.0           # 1/s, velocity loop gain k_p_v of Quad2D
SETTLE = 3.0        # s after the pitch ramp before a_n is compared


def run(method, target_h=150.0, target_speed=20.0, cruise_speed=30.0, target_x0=20.0):
	log, ramp_start = ch7.simulate_pitch_ramp(cruise_speed, method, target_h, target_speed, T_sim=T_SIM,
											  target_x0=target_x0)
	t, dt = log['t'], log['t'][1] - log['t'][0]
	# Heading error eta in NED, as in pursuit.py: eta > 0 means the target lies
	# on the +z side (below) of the flight path
	vx, vz = log['x_dot'], log['z_dot']
	V = np.hypot(vx, vz)
	rx, rz = log['target_x'] - log['x'], log['h'] - log['target_h']
	log['V'] = V
	log['eta'] = np.arctan2(vx * rz - vz * rx, vx * rx + vz * rz)
	# Normal acceleration actually flown, along n = (-u_z, u_x): (v x a) / V
	ax, az = np.gradient(vx, dt), np.gradient(vz, dt)
	log['a_n'] = (vx * az - vz * ax) / np.maximum(V, 1e-6)
	# Angle of attack (as in tailsitter_2d.py) and the angle eps from the
	# longitudinal axis b = (-sin θ, -cos θ) to the LOS, same sign rule as eta
	c, s = np.cos(log['theta']), np.sin(log['theta'])
	log['alpha'] = np.arctan2(c * vx - s * vz, -(s * vx + c * vz))
	bx, bz = -s, -c
	log['eps'] = np.arctan2(bx * rz - bz * rx, bx * rx + bz * rz)
	log['guided'] = t >= ramp_start + ch7.PITCH_RAMP_TIME
	return log, ramp_start


def summary(log, target_h):
	g = log['guided']
	close = np.flatnonzero(g & (log['R'] <= R_STANDOFF + CATCH_MARGIN))
	t_catch = log['t'][close[0]] if close.size else None
	# Overshoot: how far the aircraft went past the target altitude
	side = np.sign(target_h - log['h'][g][0])
	overshoot = max(0.0, np.max(side * (log['h'][g] - target_h)))
	# Skip the end of the pitch ramp: the flight path is still bending from vertical
	settled = log['t'] >= log['t'][g][0] + SETTLE
	return t_catch, overshoot, np.max(np.abs(log['a_n'][settled])), log['h'][-1] - target_h


def plot_laws():
	"""What each classical law points at the target: the axis or the velocity."""
	fig, axes = plt.subplots(1, 2, figsize=(11, 4.2), layout='constrained')
	lam, alpha, L = np.radians(25), np.radians(9), 10.0   # LOS angle, angle of attack (exaggerated)
	arrow = dict(arrowstyle='-|>', lw=2, mutation_scale=15)
	cases = [
		('Пряме наведення: вісь на ціль', lam, lam - alpha, COLORS['direct']),
		('Pure pursuit: швидкість на ціль', lam + alpha, lam, COLORS['pure']),
	]
	for ax, (title, axis_angle, vel_angle, color) in zip(axes, cases):
		T = L * np.array([np.cos(lam), np.sin(lam)])
		ax.plot([0, T[0]], [0, T[1]], '--', color='gray', lw=1)
		ax.text(*(0.8 * T + [0.3, -1.0]), 'лінія візування', color='gray', rotation=np.degrees(lam))
		b = np.array([np.cos(axis_angle), np.sin(axis_angle)])
		u = np.array([np.cos(vel_angle), np.sin(vel_angle)])
		# the aircraft body drawn along its longitudinal axis
		ax.plot([-0.9 * b[0], 0.9 * b[0]], [-0.9 * b[1], 0.9 * b[1]], color='k', lw=5, solid_capstyle='round')
		ax.annotate('', 5.5 * b, (0, 0), arrowprops=dict(arrow, color='k'))
		ax.text(*(5.5 * b + [-2.2, 0.6]), 'поздовжня вісь $\\mathbf{b}$')
		ax.annotate('', 4.5 * u, (0, 0), arrowprops=dict(arrow, color=color))
		ax.text(*(4.7 * u + [0, -0.6]), 'швидкість $\\mathbf{v}$', color=color)
		ang = np.linspace(vel_angle, axis_angle, 20)
		ax.plot(3.2 * np.cos(ang), 3.2 * np.sin(ang), color='k', lw=1)
		mid = (vel_angle + axis_angle) / 2
		ax.text(3.5 * np.cos(mid), 3.5 * np.sin(mid), '$\\alpha$', va='center')
		ax.plot(*T, 'o', mfc='white', mec=TARGET_COLOR, mew=2, ms=9)
		ax.text(*(T + [0.3, 0.2]), 'ціль', color=TARGET_COLOR)
		ax.set_title(title, color=color)
		ax.set_aspect('equal')
		ax.set_xlim(-1.5, 11.5)
		ax.set_ylim(-1.5, 6.5)
		ax.axis('off')
	return fig


def plot_arc():
	"""Coulter's arc: tangent to the velocity, through the target."""
	fig, ax = plt.subplots(figsize=(7.5, 4.6), layout='constrained')
	gamma = np.radians(10)        # flight-path angle
	eta = np.radians(35)          # heading error
	L = 10.0
	u = np.array([np.cos(gamma), np.sin(gamma)])
	los = np.array([np.cos(gamma + eta), np.sin(gamma + eta)])
	P, T = np.zeros(2), L * los
	rho = L / (2 * np.sin(eta))
	n = np.array([-u[1], u[0]])
	C = P + rho * n
	a0 = np.arctan2(P[1] - C[1], P[0] - C[0])
	a1 = np.arctan2(T[1] - C[1], T[0] - C[0])
	arc = np.linspace(a0, a1, 100)
	ax.plot(C[0] + rho * np.cos(arc), C[1] + rho * np.sin(arc), color=COLORS['arc'], lw=2,
			label='дуга, радіус $\\rho = R / (2\\sin\\eta)$')
	ax.plot(*zip(P, T), '--', color='gray', lw=1)
	ax.plot(*zip(P, C), ':', color=COLORS['arc'], lw=1)
	ax.plot(*zip(T, C), ':', color=COLORS['arc'], lw=1)
	ax.plot(*C, '+', color=COLORS['arc'], ms=10)
	ax.text(*(C + [0.3, 0]), 'центр дуги', color=COLORS['arc'], va='center')
	arrow = dict(arrowstyle='-|>', lw=2, mutation_scale=15)
	ax.annotate('', P + 4 * u, P, arrowprops=dict(arrow, color='k'))
	ax.text(*(P + 4.2 * u + [0, -0.6]), r'$\mathbf{u} = \mathbf{v}/V$', ha='left')
	ax.annotate('', P + 4.5 * los, P, arrowprops=dict(arrow, color=COLORS['pure']))
	ax.text(*(P + 4.6 * los + [-0.3, 0.3]), r'$\mathbf{v}_{sp}$ pure pursuit',
			color=COLORS['pure'], ha='right')
	an = P + 2.8 * n
	ax.annotate('', an, P, arrowprops=dict(arrow, color=COLORS['arc']))
	ax.text(*(an + [-0.2, 0.1]), '$a_n$', color=COLORS['arc'], ha='right')
	ang = np.linspace(gamma, gamma + eta, 30)
	ax.plot(2.2 * np.cos(ang), 2.2 * np.sin(ang), color='k', lw=1)
	ax.text(*(2.5 * np.array([np.cos(gamma + eta / 2), np.sin(gamma + eta / 2)])), r'$\eta$', va='center')
	ax.plot(*P, 'o', color='k')
	ax.text(*(P + [0, -0.8]), 'апарат', ha='center', va='top')
	ax.plot(*T, 'o', mfc='white', mec=TARGET_COLOR, mew=2, ms=9)
	ax.text(*(T + [0.4, 0.2]), 'ціль', color=TARGET_COLOR)
	ax.text(*(0.55 * T + [0.5, -0.9]), '$R$', color='gray')
	ax.set_aspect('equal')
	ax.set_xlim(-2, 12)
	ax.set_ylim(-2, 10)
	ax.axis('off')
	ax.legend(loc='lower right', fontsize=9, frameon=False)
	return fig


def plot_turn_rate():
	"""Turn rate per unit sin(eta) for each law as a function of the range."""
	R = np.linspace(5, 300, 400)
	fig, ax = plt.subplots(figsize=(7.5, 3.6), layout='constrained')
	ax.axhline(K_V, color=COLORS['pure'], label=r'швидкість на ціль: $\omega / \sin\eta = k_v$')
	for V, ls in [(20, '-'), (30, '--')]:
		ax.plot(R, 2 * V / np.maximum(R, R_MIN), ls, color=COLORS['arc'],
				label=rf'дугою, $V = {V}$ м/с: $2V / R$')
		ax.plot(2 * V / K_V, K_V, 'o', color=COLORS['arc'], mfc='white')
	ax.axvline(R_MIN, ls=':', color='gray')
	ax.text(R_MIN + 3, 1.75, r'$R_{min}$', color='gray')
	ax.set(xlabel='дальність R, м', ylabel=r'$\omega / \sin\eta$, 1/с', ylim=(0, 2.2), xlim=(0, 300))
	ax.grid(alpha=0.3)
	ax.legend(fontsize=9)
	return fig


def plot_pursuit(runs, ramp_start, target_h, target_speed):
	fig = plt.figure(figsize=(12, 9.5), layout='constrained')
	grid = fig.add_gridspec(3, 2, height_ratios=[1.1, 1, 1])
	paths = fig.add_subplot(grid[0, :])
	axes = [fig.add_subplot(grid[r, c]) for r in (1, 2) for c in (0, 1)]
	ax_h, ax_R, ax_eta, ax_eps = axes
	start = ramp_start + ch7.PITCH_RAMP_TIME
	first = runs[0][1]
	shown = first['t'] <= 70
	paths.plot(first['target_x'][shown], first['target_h'][shown], '--', color=TARGET_COLOR, label='Ціль')
	for method, log in runs:
		c, name = COLORS[method], NAMES[method]
		paths.plot(log['x'][shown], log['h'][shown], color=c, label=name)
		for tk in np.arange(start, 50, 6.0):
			i = np.searchsorted(log['t'], tk)
			paths.plot([log['x'][i], log['target_x'][i]], [log['h'][i], log['target_h'][i]], color=c, lw=0.7, alpha=0.5)
		g = log['guided']
		ax_h.plot(log['t'], log['h'], color=c, label=name)
		ax_R.plot(log['t'], log['R'], color=c, label=name)
		ax_eta.plot(log['t'][g], np.degrees(log['eta'][g]), color=c, label=name)
		ax_eps.plot(log['t'][g], np.degrees(log['eps'][g]), color=c, label=name)
	paths.set(xlabel='x, м', ylabel='висота h, м',
			  title=f'Ціль: старт x = {first["target_x"][0]:g} м, {target_h:g} м, {target_speed:g} м/с. Тонкі лінії — лінія візування кожні 6 с')
	ax_h.axhline(target_h, ls=':', color=TARGET_COLOR, label='висота цілі')
	ax_h.set(ylabel='висота h, м')
	ax_R.axhline(R_STANDOFF, ls=':', color='gray', label='дистанція супроводу')
	ax_R.set(ylabel='дальність R, м')
	ax_eta.set(ylabel='η: швидкість → ціль, °', ylim=(-10, 10))
	ax_eps.set(ylabel='ε: поздовжня вісь → ціль, °', ylim=(-10, 10))
	for a in axes:
		a.set_xlabel('t, с')
		a.set_xlim(0, 70)
		a.axvspan(0, start, color='gray', alpha=0.1)
	for a in [paths] + axes:
		a.grid(alpha=0.3)
		a.legend(fontsize=9)
	return fig


def main():
	parser = argparse.ArgumentParser(description='Chase a moving target with direct and pure pursuit.')
	parser.add_argument('--target-dir', type=int, choices=(1, -1), default=1,
						help='target direction: 1 toward +x (tail chase), -1 toward -x (head-on)')
	parser.add_argument('--target-x', type=float, default=20.0, metavar='M',
						help='target position x at t = 0, from 0 to 1500 m (default: 20)')
	parser.add_argument('--target-height', type=float, default=150.0, metavar='M',
						help='target altitude, from 60 to 200 m (default: 150)')
	parser.add_argument('--target-speed', type=float, default=20.0, metavar='M/S',
						help='target speed, from 15 to 28 m/s (default: 20)')
	parser.add_argument('--cruise-speed', type=float, default=30.0, metavar='M/S',
						help='maximum aircraft speed, from 15 to 30 m/s (default: 30)')
	parser.add_argument('--no-show', action='store_true', help='save figures without opening a window')
	args = parser.parse_args()
	if not 0 <= args.target_x <= 1500:
		parser.error('--target-x must be between 0 and 1500 m')
	if not 60 <= args.target_height <= 200:
		parser.error('--target-height must be between 60 and 200 m')
	if not 15 <= args.target_speed <= 28:
		parser.error('--target-speed must be between 15 and 28 m/s')
	if not 15 <= args.cruise_speed <= 30:
		parser.error('--cruise-speed must be between 15 and 30 m/s')

	os.makedirs(FIG_DIR, exist_ok=True)
	runs = []
	for method in NAMES:
		log, ramp_start = run(method, args.target_height, args.target_dir * args.target_speed, args.cruise_speed,
							  args.target_x)
		runs.append((method, log))
	figs = {
		'08_laws': plot_laws(),
		'08_arc': plot_arc(),
		'08_turn_rate': plot_turn_rate(),
		'08_pursuit': plot_pursuit(runs, ramp_start, args.target_height, args.target_speed),
	}
	for name, fig in figs.items():
		path = os.path.join(FIG_DIR, name + '.png')
		fig.savefig(path, dpi=130, bbox_inches='tight')
		print('saved', path)

	print(f'speed law time constant 1/K_R = {1 / K_R:.1f} s')
	for method, log in runs:
		t_catch, overshoot, a_peak, dh = summary(log, args.target_height)
		catch = f'{t_catch:.1f} с' if t_catch is not None else 'не наздогнав'
		if log['t_pass'] is not None:
			catch = f'ціль пролетіла повз при t = {log["t_pass"]:.1f} с'
		print(f'{NAMES[method]}: R ≤ {R_STANDOFF + CATCH_MARGIN:g} м при t = {catch}, '
			  f'перельот по висоті {overshoot:.1f} м, max |a_n| = {a_peak:.2f} м/с², '
			  f'кінцева R = {log["R"][-1]:.1f} м, h - h_цілі = {dh:+.2f} м, '
			  f'α = {np.degrees(log["alpha"][-1]):.1f}°')
	if not args.no_show:
		plt.show()


if __name__ == '__main__':
	main()
