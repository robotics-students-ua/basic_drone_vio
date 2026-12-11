"""
Pursuit guidance for a moving target (chapter 8).

The target flies level at a fixed altitude with constant speed toward +x.
All laws use the same speed law and differ only in what they point at the
target.

    r = p_target - p        line of sight (LOS), R = |r|
    u = v / |v|             current flight direction
    b = (-sin θ, -cos θ)    longitudinal (thrust) axis of the tailsitter, -z_B
    eta = angle(u, r)       heading error, sin(eta) = (u x r) / R
                            (NED: eta > 0 means the target is below the path)

Direct pursuit ('direct', attitude pursuit): the longitudinal axis points at
the target,
    θ_sp = atan2(-r_x, -r_z),
and the thrust along b holds the speed. The velocity follows the body only
up to the angle of attack, so it lags the LOS by α.

Pure pursuit ('pure', velocity pursuit): the velocity vector points at the
target,
    v_sp = V_cmd r / R.

Pure pursuit by curvature ('arc', Coulter's path-tracking method, as in
web/sim/route.js): fly the arc tangent to v that passes through the target,
    a_n = 2 V^2 sin(eta) / R.
It also drives the velocity onto the LOS: it is another way to implement
pure pursuit, with a turn rate that grows as the range shrinks.

Proportional navigation ('pn'): turn the velocity in proportion to the
rotation rate of the LOS,
    a_n = N V dλ/dt,   λ = atan2(r_z, r_x),   dλ/dt = (r x dr/dt) / R^2,
with dr/dt = v_target - v. It does not aim at the target: it keeps the LOS
direction constant, which for a non-manoeuvring target is a straight
collision course ahead of it.

Speed law (common to all). Tail chase (target flies toward +x): close in
until the aircraft trails the target by R_STANDOFF, then match its speed:
    V_cmd = clip(V_target + K_R (R - R_STANDOFF), V_MIN, V_max)
Head-on (target flies toward -x): there is nothing to trail, so V_cmd = V_max.
The planar tailsitter cannot turn around, so a head-on engagement ends when
the target passes behind the flight path (|eta| > 90°, target_passed());
the closest range reached is the miss distance.

Mirror of web/sim/pursuit.js: keep the two in sync.
"""
import math

R_STANDOFF = 30.0   # m, distance kept behind the target
K_R = 0.15          # 1/s, closing speed per metre of extra range
V_MIN = 15.0        # m/s, slowest wing-borne speed used in cruise
R_MIN = 30.0        # m, bounds the curvature gain of 'arc' at short range
N_PN = 3.0          # navigation constant of 'pn'

METHODS = ('direct', 'pure', 'arc', 'pn')


def speed_command(R, target_vx, max_speed):
	if target_vx < 0:
		return max_speed  # head-on: intercept as fast as possible
	return min(max(target_vx + K_R * (R - R_STANDOFF), V_MIN), max_speed)


def target_passed(eta):
	"""True once the target is behind the flight path: the head-on pass is over."""
	return abs(eta) > math.pi / 2


def pursue(aircraft, method, target_x, target_z, target_vx, max_speed):
	"""Set the aircraft's setpoints for one step. The target flies level with
	velocity (target_vx, 0); target_vx < 0 means toward -x. Returns (R, eta)."""
	dx, dz = target_x - aircraft.x, target_z - aircraft.z
	R = math.hypot(dx, dz)
	V = math.hypot(aircraft.x_dot, aircraft.z_dot)
	ux, uz = (aircraft.x_dot / V, aircraft.z_dot / V) if V > 1e-6 else (1.0, 0.0)
	eta = math.atan2(ux * dz - uz * dx, ux * dx + uz * dz)
	V_cmd = speed_command(R, target_vx, max_speed)
	if method == 'direct':
		# Axis on the target: -z_B = (-sin θ, -cos θ) = r / R
		theta = math.atan2(-dx, -dz)
		bx, bz = -math.sin(theta), -math.cos(theta)
		# Thrust along b: speed P-term plus what drag and gravity take away along b
		F_x, F_z = aircraft.aero_at(aircraft.theta, aircraft.x_dot, aircraft.z_dot)[:2]
		T = aircraft.m * aircraft.k_p_v * (V_cmd - V) - (F_x * bx + (F_z + aircraft.m * aircraft.g) * bz)
		aircraft.set_mode('stab')
		aircraft.theta_sp = theta
		aircraft.T_z_sp = max(T, 0.0)
	elif method == 'pure':
		aircraft.set_mode('velocity')
		aircraft.x_dot_sp = V_cmd * dx / R
		aircraft.z_dot_sp = V_cmd * dz / R
	elif method in ('arc', 'pn'):
		if method == 'arc':
			a_n = 2 * V ** 2 * math.sin(eta) / max(R, R_MIN)
		else:
			r_dot_x, r_dot_z = target_vx - aircraft.x_dot, -aircraft.z_dot
			lambda_dot = (dx * r_dot_z - dz * r_dot_x) / R ** 2
			a_n = N_PN * V * lambda_dot
		a_t = aircraft.k_p_v * (V_cmd - V)
		aircraft.set_mode('acceleration')
		# a_n acts along the normal n = (-uz, ux); eta > 0 means the target lies
		# on the n side of the flight path, so a_n > 0 turns toward it
		aircraft.a_x_sp = a_t * ux - a_n * uz
		aircraft.a_z_sp = a_t * uz + a_n * ux
	else:
		raise ValueError(f'unknown pursuit method {method!r}')
	return R, eta
