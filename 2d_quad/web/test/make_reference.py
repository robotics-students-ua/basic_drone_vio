"""
Reference trajectories from quad_2d.py / tailsitter_2d.py for the JS ports
(quad2d.js / tailsitter2d.js).
Run from 2d_quad/web/test:  python3 make_reference.py  ->  reference.json
Then:                       node compare.mjs
"""
import json
import os
import sys

import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..', '..'))
from quad_2d import Quad2D
from tailsitter_2d import Tailsitter2D

VEHICLES = {'quad': Quad2D, 'tailsitter': Tailsitter2D}

T_SIM = 20.0
LOG_EVERY = 10  # steps

# name, constructor args, mode, settings applied after reset, events [(t, attr, value)]
SCENARIOS = [
	('crash', {}, 'crash', {}, [(1.0, 'T_z_sp', 9.91), (1.0, 'M_y_sp', 0.001)]),
	('acro', {}, 'acro', {}, [(1.0, 'theta_dot_sp', 0.1), (3.0, 'theta_dot_sp', -0.1), (5.0, 'theta_dot_sp', 0.0)]),
	('stab', {}, 'stab', {}, [(1.0, 'theta_sp', 0.2), (6.0, 'theta_sp', -0.1)]),
	('acceleration', {}, 'acceleration', {}, [(1.0, 'a_x_sp', 1.0), (1.0, 'a_z_sp', -0.5), (4.0, 'a_x_sp', -1.0), (8.0, 'a_x_sp', 0.0), (8.0, 'a_z_sp', 0.0)]),
	('velocity', {}, 'velocity', {}, [(1.0, 'x_dot_sp', 2.0), (1.0, 'z_dot_sp', -1.0), (10.0, 'x_dot_sp', 0.0), (10.0, 'z_dot_sp', 0.0)]),
	('position', {}, 'position', {'x_sp': 0.0, 'z_sp': -10.0}, [(1.0, 'x_sp', 5.0), (1.0, 'z_sp', -15.0)]),
	('position_all_features', {'u_max': 9.81, 'motor_tau': 0.05}, 'position',
		{'x_sp': 0.0, 'z_sp': -10.0, 'k_i_v': 0.3, 'theta_max': 0.26, 'F_dist': [1.0, 0.5]},
		[(1.0, 'x_sp', 30.0), (1.0, 'z_sp', -25.0)]),
	('stab_saturated', {'u_max': 9.81, 'motor_tau': 0.02}, 'stab',
		{'T_z_sp': 19.0, 'K_p_theta_dot': 1.0, 'K_p_theta': 8.0},
		[(0.5, 'theta_sp', -0.35), (2.0, 'theta_sp', 0.35)]),
	# tailsitter (chapter 7): name starts with 'tailsitter'
	('tailsitter_transition', {}, 'velocity', {},
		[(1.0, 'x_dot_sp', 15.0), (12.0, 'x_dot_sp', 0.0)]),
	('tailsitter_transition_motors', {'u_max': 9.81, 'motor_tau': 0.05}, 'velocity', {},
		[(1.0, 'x_dot_sp', 12.0), (1.0, 'z_dot_sp', -1.0), (10.0, 'z_dot_sp', 0.0), (12.0, 'x_dot_sp', -2.0)]),
	('tailsitter_no_comp', {}, 'velocity', {'aero_comp': False},
		[(1.0, 'x_dot_sp', 10.0)]),
	('tailsitter_stab', {}, 'stab', {'T_z_sp': 12.0},
		[(1.0, 'theta_sp', -1.2), (3.0, 'T_z_sp', 4.0), (8.0, 'theta_sp', 0.0), (8.0, 'T_z_sp', 9.81)]),
]

FIELDS = ['x', 'z', 'theta', 'x_dot', 'z_dot', 'theta_dot', 'u1', 'u2', 'T_z_sp', 'M_y_sp', 'theta_sp']


def as_value(v):
	return np.array(v, dtype=float) if isinstance(v, list) else v


def vehicle(name):
	return 'tailsitter' if name.startswith('tailsitter') else 'quad'


def run(name, ctor, mode, settings, events):
	q = VEHICLES[vehicle(name)](**ctor)
	q.reset()
	q.set_mode(mode)
	for k, v in settings.items():
		setattr(q, k, as_value(v))
	n = int(round(T_SIM / q.dt))
	log = []
	for i in range(n):
		for (te, attr, value) in events:
			if i == int(round(te / q.dt)):
				setattr(q, attr, as_value(value))
		q.update_control()
		q.step()
		if i % LOG_EVERY == 0:
			log.append([float(getattr(q, f)) for f in FIELDS])
	return log


def main():
	out = {'T_sim': T_SIM, 'log_every': LOG_EVERY, 'fields': FIELDS, 'scenarios': []}
	for name, ctor, mode, settings, events in SCENARIOS:
		out['scenarios'].append({
			'name': name, 'vehicle': vehicle(name), 'ctor': ctor, 'mode': mode, 'settings': settings,
			'events': events, 'log': run(name, ctor, mode, settings, events),
		})
	path = os.path.join(os.path.dirname(__file__), 'reference.json')
	with open(path, 'w') as f:
		json.dump(out, f)
	print(f'wrote {path}: {len(SCENARIOS)} scenarios')


if __name__ == '__main__':
	main()
