"""
Chapter 7: planar tailsitter.

1. Aerodynamic coefficients C_L(alpha), C_D(alpha) over the full circle.
2. Trim: attitude and thrust for level flight at every speed (hover -> cruise).
3. Transition: hover -> 15 m/s -> hover, with and without the aerodynamic
   model in the controller.
4. Alternate transition: vertical launch -> 100 m -> 90° pitch ramp -> cruise.
   A moving target illustrates the relative position vector during this run.
   simulate_pitch_ramp() can also chase the target (pursuit.py); the
   comparison of guidance laws is in 5.pursuit.py (chapter 8).

Figures are saved to chapters/figures/ (used by chapters/07_tailsitter.qmd).
Run:  python3 4.tailsitter_transition.py [--pitch-ramp] [--cruise-speed 30] [--no-show]
"""
import argparse
import os

import matplotlib.pyplot as plt
import numpy as np

from pursuit import pursue, target_passed
from tailsitter_2d import Tailsitter2D, trim

FIG_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), 'chapters', 'figures')
V_CRUISE = 15.0     # m/s
V_PITCH_RAMP_MAX = 30.0  # m/s, maximum selectable cruise setpoint
CRUISE_SPEED_SLEW = 1.0  # m/s², rate of change of the cruise speed setpoint
Z_HOLD = -20.0      # m, altitude held by a P loop on top of the velocity mode
K_Z = 0.5           # 1/s
Z_PITCH_RAMP = -100.0   # m, start the pitch ramp here and hold this altitude in cruise
V_CLIMB = 11.0        # m/s, upward speed setpoint until the pitch ramp starts
PITCH_RAMP_TIME = 2.0   # s
TARGET_START_X = 20.0   # m
TARGET_H = 100.0        # m above ground
TARGET_SPEED = 20.0     # m/s toward +x


def plot_coefficients(ts):
	alpha = np.radians(np.linspace(-180, 180, 1441))
	CL, CD = np.array([ts.coefficients(a) for a in alpha]).T
	fig, ax = plt.subplots(1, 2, figsize=(11, 3.8))
	deg = np.degrees(alpha)
	ax[0].plot(deg, CL, label='$C_L$')
	ax[0].plot(deg, CD, label='$C_D$')
	ax[0].set_xlim(-180, 180)
	ax[0].set_xticks(range(-180, 181, 45))
	ax[0].set_title('Весь діапазон кутів атаки')
	near = np.abs(deg) <= 40
	ax[1].plot(deg[near], CL[near], label='$C_L$ (модель)')
	ax[1].plot(deg[near], ts.CL_alpha * alpha[near], '--', color='gray', label=r'$C_{L\alpha}\,\alpha$ (без зриву)')
	ax[1].plot(deg[near], CD[near], label='$C_D$')
	ax[1].axvspan(-np.degrees(ts.alpha_stall), np.degrees(ts.alpha_stall), color='C2', alpha=0.08, label='безвідривне обтікання')
	ax[1].set_ylim(-1.5, 1.5)
	ax[1].set_title('Біля нуля: зрив потоку при $|\\alpha| \\approx 15°$')
	for a in ax:
		a.set_xlabel('кут атаки α, °')
		a.grid(alpha=0.3)
		a.legend(fontsize=9)
	fig.tight_layout()
	return fig


def trim_curve(ts, speeds):
	rows, th = [], 0.0
	for V in speeds:
		th, T = trim(ts, V, theta_guess=th)
		alpha = ts.aero_at(th, V, 0.0)[3]
		rows.append((th, T, alpha))
	return np.array(rows)


def plot_trim(ts):
	V = np.linspace(0, 20, 201)
	th, T, alpha = trim_curve(ts, V).T
	fig, ax = plt.subplots(1, 3, figsize=(12, 3.6))
	ax[0].plot(V, np.degrees(th))
	ax[0].set_ylabel('θ, °')
	ax[0].set_title('Кут тангажу')
	ax[1].plot(V, T / (ts.m * ts.g), label='tailsitter')
	ax[1].axhline(1.0, color='gray', ls='--', label='квадрокоптер (без опору)')
	ax[1].set_ylabel('T / mg')
	ax[1].set_title('Потрібна тяга')
	ax[2].plot(V[1:], np.degrees(alpha[1:]))  # at V = 0 the angle of attack is undefined
	ax[2].axhline(np.degrees(ts.alpha_stall), color='C3', ls=':', label='зрив')
	ax[2].set_ylabel('α, °')
	ax[2].set_title('Кут атаки')
	for a in ax:
		a.set_xlabel('швидкість V, м/с')
		a.grid(alpha=0.3)
		a.axvspan(0, 9, color='C1', alpha=0.08, label='крило в зриві')
		a.legend(fontsize=9)
	fig.tight_layout()
	return fig


def simulate(aero_comp, T_sim=40.0, t_go=2.0, t_back=20.0):
	ts = Tailsitter2D()
	ts.reset(z=Z_HOLD)
	ts.aero_comp = aero_comp
	ts.set_mode('velocity')
	n = int(round(T_sim / ts.dt))
	log = {k: np.zeros(n) for k in ['t', 'x', 'z', 'theta', 'theta_sp', 'x_dot', 'z_dot', 'T', 'alpha', 'L', 'D']}
	for i in range(n):
		t = i * ts.dt
		ts.x_dot_sp = V_CRUISE if t_go <= t < t_back else 0.0
		ts.z_dot_sp = K_Z * (Z_HOLD - ts.z)
		ts.update_control()
		ts.step()
		for k, v in [('t', t), ('x', ts.x), ('z', ts.z), ('theta', ts.theta), ('theta_sp', ts.theta_sp),
					 ('x_dot', ts.x_dot), ('z_dot', ts.z_dot), ('T', ts.u1 + ts.u2), ('alpha', ts.alpha),
					 ('L', ts.L), ('D', ts.D)]:
			log[k][i] = v
	return log


def simulate_pitch_ramp(cruise_speed=V_CRUISE, pursuit=None, target_h=TARGET_H,
						target_vx=TARGET_SPEED, T_sim=45.0, target_x0=TARGET_START_X):
	# Same sequence as the browser's vertical launch in web/sim/world.js.
	# pursuit: None keeps level cruise, otherwise a method of pursuit.py chases
	# the target. target_vx < 0: the target flies toward -x (head-on); after
	# it passes, the aircraft holds the altitude of the pass.
	ts = Tailsitter2D()
	ts.reset(z=-0.33)  # stand on the trailing edges of the wings
	ramp_start = None
	ramp_steps = round(PITCH_RAMP_TIME / ts.dt)
	samples = []
	t_pass, z_pass = None, None
	for i in range(round(T_sim / ts.dt)):
		t = i * ts.dt
		target_x = target_x0 + target_vx * t
		if ramp_start is None and ts.z <= Z_PITCH_RAMP:
			ramp_start = i

		if ramp_start is None:
			a_z = np.clip(ts.k_p_v * (-V_CLIMB - ts.z_dot), -ts.a_max, ts.a_max)
			ts.T_z_sp = ts.m * (ts.g - a_z)
		elif i - ramp_start <= ramp_steps:
			ts.theta_sp = -np.pi / 2 * ((i - ramp_start) / ramp_steps)
			ts.T_z_sp = ts.m * ts.g
		else:
			cruise_elapsed = (i - ramp_start - ramp_steps) * ts.dt
			speed = min(cruise_speed, V_CRUISE + CRUISE_SPEED_SLEW * cruise_elapsed)
			if pursuit and t_pass is None:
				_, eta = pursue(ts, pursuit, target_x, -target_h, target_vx, speed)
				if target_vx < 0 and target_passed(eta):
					t_pass, z_pass = t, ts.z
			if not pursuit or t_pass is not None:
				z_hold = Z_PITCH_RAMP if z_pass is None else z_pass
				ts.set_mode('velocity')
				ts.x_dot_sp = speed
				ts.z_dot_sp = K_Z * (z_hold - ts.z)

		ts.update_control()
		samples.append((t, ts.x, -ts.z, ts.x_dot, ts.z_dot, ts.theta, ts.theta_sp, ts.u1 + ts.u2))
		ts.step()
	keys = ('t', 'x', 'h', 'x_dot', 'z_dot', 'theta', 'theta_sp', 'T')
	log = dict(zip(keys, np.array(samples).T))
	log['target_x'] = target_x0 + target_vx * log['t']
	log['target_h'] = np.full_like(log['t'], target_h)
	log['R'] = np.hypot(log['target_x'] - log['x'], log['target_h'] - log['h'])
	log['t_pass'] = t_pass
	return log, ramp_start * ts.dt


def plot_pitch_ramp(log, ramp_start, cruise_speed=V_CRUISE):
	fig, ax = plt.subplots(2, 2, figsize=(12, 6.5), sharex=True)
	t = log['t']
	ax[0, 0].plot(t, log['h'])
	ax[0, 0].axhline(-Z_PITCH_RAMP, ls=':', color='gray', label='цільова висота')
	ax[0, 0].set_ylabel('висота h, м')
	ax[0, 1].plot(t, log['x_dot'], label='горизонтальна')
	ax[0, 1].plot(t, -log['z_dot'], color='C2', label='вертикальна (вгору)')
	ax[0, 1].axhline(cruise_speed, ls=':', color='gray', label='крейсерська швидкість')
	ax[0, 1].set_ylabel('швидкість, м/с')
	ax[1, 0].plot(t, np.degrees(log['theta']), label='фактичний кут')
	ax[1, 0].plot(t, np.degrees(log['theta_sp']), '--', label='уставка')
	ax[1, 0].set_ylabel('тангаж θ, °')
	ax[1, 1].plot(t, log['T'])
	ax[1, 1].set_ylabel('тяга T, Н')
	for a in ax.flat:
		a.axvspan(ramp_start, ramp_start + PITCH_RAMP_TIME, color='C1', alpha=0.15, label='поворот на 90°')
		a.grid(alpha=0.3)
		a.legend(fontsize=9)
	for a in ax[1]:
		a.set_xlabel('t, с')
	fig.tight_layout()
	return fig


def plot_pitch_ramp_paths(log, ramp_start):
	fig, ax = plt.subplots(figsize=(12, 3.3), layout='constrained')
	t, x, h = log['t'], log['x'], log['h']
	target_x, target_h = log['target_x'], log['target_h']
	# Draw the relative vector at matching times during launch, climb, and cruise.
	indices = np.searchsorted(t, [0, ramp_start / 2, ramp_start + PITCH_RAMP_TIME, t[-1]])
	from_x, from_h = x[indices], h[indices]
	to_x, to_h = target_x[indices], target_h[indices]
	ax.plot(x, h, color='C1', label='Траєкторія tailsitter')
	ax.plot(target_x, target_h, '--', color='#8e4496', label='Траєкторія цілі')
	ax.quiver(from_x, from_h, to_x - from_x, to_h - from_h, angles='xy',
			  scale_units='xy', scale=1, width=0.0025, color='#344878', label='Вектор до цілі')
	ax.scatter(from_x, from_h, color='C1', s=18, zorder=3)
	ax.scatter(to_x, to_h, facecolors='white', edgecolors='#8e4496', s=24, zorder=3)
	for i, tx, th in zip(indices, to_x, to_h):
		ax.annotate(f'{t[i]:.1f} с', (tx, th), xytext=(0, 14), textcoords='offset points', ha='center')
	ax.set_aspect('equal', adjustable='box')
	ax.set(xlabel='x, м', ylabel='висота h, м', ylim=(-8, 138))
	ax.grid(alpha=0.3)
	ax.legend(loc='lower center', ncols=3, fontsize=9)
	return fig


def plot_transition(runs):
	fig, ax = plt.subplots(2, 2, figsize=(12, 6.5), sharex=True)
	for name, log, style in runs:
		t = log['t']
		ax[0, 0].plot(t, log['x_dot'], style, label=name)
		ax[0, 1].plot(t, -log['z'], style, label=name)
		ax[1, 0].plot(t, np.degrees(log['theta']), style, label=name)
		ax[1, 1].plot(t, log['T'], style, label=name)
	ax[0, 0].plot(t, np.where((t >= 2) & (t < 20), V_CRUISE, 0), ':', color='gray', label='уставка')
	ax[0, 0].set_ylabel('ẋ, м/с')
	ax[0, 1].set_ylabel('висота h, м')
	ax[1, 0].set_ylabel('θ, °')
	ax[1, 1].set_ylabel('тяга T, Н')
	ax[1, 1].axhline(9.81, color='gray', ls='--', lw=0.8)
	for a in ax.flat:
		a.grid(alpha=0.3)
		a.legend(fontsize=9)
	for a in ax[1]:
		a.set_xlabel('t, с')
	fig.tight_layout()
	return fig


def draw_vehicle(ax, x, z, theta, r=0.5, scale=2.5, color='k'):
	# arm along x_B and the two wings along z_B (body frame -> world, h = -z)
	c, s = np.cos(theta), np.sin(theta)
	def w(bx, bz):
		return x + scale * (c * bx + s * bz), -(z + scale * (-s * bx + c * bz))
	for p, q in [((-r, 0), (r, 0)), ((r, -0.07), (r, 0.33)), ((-r, -0.07), (-r, 0.33))]:
		(x0, h0), (x1, h1) = w(*p), w(*q)
		ax.plot([x0, x1], [h0, h1], color=color, lw=2)
	xt, ht = w(0, -0.6)
	xc, hc = w(0, 0)
	ax.annotate('', (xt, ht), (xc, hc), arrowprops=dict(arrowstyle='->', color='C2'))


def plot_trajectory(log):
	t, x, h, theta = log['t'], log['x'], -log['z'], log['theta']
	dt = t[1] - t[0]
	parts = [('Прямий перехід', [2.0, 3.5, 4.5, 5.5, 7.0]),
			 ('Зворотний перехід', [22.5, 23.5, 24.5, 25.5, 28.0])]
	fig, ax = plt.subplots(1, 2, figsize=(12, 3.0))
	for a, (title, times) in zip(ax, parts):
		i0, i1 = int(times[0] / dt) - 50, int(times[-1] / dt) + 50
		a.plot(x[i0:i1], h[i0:i1], color='C1', lw=1)
		for tk in times:
			i = int(round(tk / dt))
			draw_vehicle(a, x[i], log['z'][i], theta[i])
			a.text(x[i], h[i] - 3.0, f'{tk:g} с', ha='center', fontsize=8, color='gray')
		a.set_aspect('equal')
		a.set_ylim(16, 25)
		a.set_xlabel('x, м')
		a.set_ylabel('h, м')
		a.set_title(title)
		a.grid(alpha=0.3)
	fig.suptitle('Апарат збільшено в 2.5 раза, зелена стрілка — напрямок тяги', fontsize=10, color='gray')
	fig.tight_layout()
	return fig


def main():
	parser = argparse.ArgumentParser(description='Simulate planar tailsitter transitions.')
	parser.add_argument('--pitch-ramp', action='store_true', help='run the vertical launch and pitch ramp')
	parser.add_argument('--cruise-speed', type=float, metavar='M/S',
						help='post-ramp cruise setpoint, from 15 to 30 m/s (default: 15)')
	parser.add_argument('--no-show', action='store_true', help='save figures without opening a window')
	args = parser.parse_args()
	cruise_speed = V_CRUISE if args.cruise_speed is None else args.cruise_speed
	if args.cruise_speed is not None and not args.pitch_ramp:
		parser.error('--cruise-speed requires --pitch-ramp')
	if not V_CRUISE <= cruise_speed <= V_PITCH_RAMP_MAX:
		parser.error('--cruise-speed must be between 15 and 30 m/s')

	os.makedirs(FIG_DIR, exist_ok=True)
	if args.pitch_ramp:
		log, ramp_start = simulate_pitch_ramp(cruise_speed)
		figs = {
			'07_pitch_ramp': plot_pitch_ramp(log, ramp_start, cruise_speed),
			'07_pitch_ramp_paths': plot_pitch_ramp_paths(log, ramp_start),
		}
		for name, fig in figs.items():
			path = os.path.join(FIG_DIR, name + '.png')
			fig.savefig(path, dpi=130, bbox_inches='tight')
			print('saved', path)
		start = np.searchsorted(log['t'], ramp_start)
		print(f'pitch ramp: t = {ramp_start:.2f}–{ramp_start + PITCH_RAMP_TIME:.2f} s, '
			  f'climb speed at entry = {-log["z_dot"][start]:.2f} m/s')
		print(f'final: h = {log["h"][-1]:.2f} m, ẋ = {log["x_dot"][-1]:.2f} m/s, '
			  f'θ = {np.degrees(log["theta"][-1]):.1f}°')
		if not args.no_show:
			plt.show()
		return

	ts = Tailsitter2D()

	figs = {'07_coefficients': plot_coefficients(ts), '07_trim': plot_trim(ts)}

	with_model = simulate(aero_comp=True)
	without_model = simulate(aero_comp=False)
	figs['07_transition'] = plot_transition([
		('з моделлю аеродинаміки', with_model, '-'),
		('регулятор квадрокоптера', without_model, '--'),
	])
	figs['07_trajectory'] = plot_trajectory(with_model)

	for name, fig in figs.items():
		path = os.path.join(FIG_DIR, name + '.png')
		fig.savefig(path, dpi=130, bbox_inches='tight')
		print('saved', path)

	# a few numbers quoted in the chapter
	speeds = np.arange(0, 20.5, 0.5)
	table = trim_curve(ts, speeds)  # sweep: each trim starts from the previous one
	for V in [0, 3, 5, 7, 9, 12, 15, 20]:
		th, T, alpha = table[np.argmin(np.abs(speeds - V))]
		print(f'trim V={V:4.1f} м/с: θ={np.degrees(th):6.1f}°, T={T:5.2f} Н ({T / 9.81:4.2f} mg), α={np.degrees(alpha):5.1f}°')
	for name, log in [('з моделлю', with_model), ('без моделі', without_model)]:
		k = log['t'] < 20
		print(f'{name}: ẋ(t=19.9)={log["x_dot"][k][-1]:5.2f} м/с, h від {-log["z"][k].max():.1f} до {-log["z"][k].min():.1f} м, '
			  f'T(t=19.9)={log["T"][k][-1]:.2f} Н')
	if not args.no_show:
		plt.show()


if __name__ == '__main__':
	main()
