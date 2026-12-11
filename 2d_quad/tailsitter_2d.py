import math

import numpy as np

from quad_2d import Quad2D


class Tailsitter2D(Quad2D):
	"""Planar tailsitter: the quad from chapter 1 with a wing (chapter 7).

	Same rotors, same body frame and same theta: theta = 0 is hover (wing
	vertical), theta ≈ -90° is wing-borne flight to +x. The wing chord lies
	along z_B, its leading edge points along -z_B (the thrust direction).
	"""

	def __init__(self, rho=1.225, S=0.25, CL_alpha=4.0, CD_0=0.05, alpha_stall=np.radians(15),
				 stall_sharpness=20.0, z_ac=0.03, **kwargs):
		self.rho = rho                      # air density (kg/m^3)
		self.S = S                          # wing area (m^2)
		self.CL_alpha = CL_alpha            # lift slope before stall (1/rad)
		self.CD_0 = CD_0                    # zero-lift drag coefficient
		self.alpha_stall = alpha_stall      # stall angle (rad)
		self.stall_sharpness = stall_sharpness
		self.z_ac = z_ac                    # aerodynamic centre behind the CoM along +z_B (m), > 0 = stable
		super().__init__(**kwargs)

	def reset(self, **kwargs):
		super().reset(**kwargs)
		# faster attitude loop than the quad: in cruise lift changes ~140 m/s^2 per rad of pitch
		self.K_p_theta_dot = 0.6
		self.K_p_theta = 6.0
		self.aero_comp = True               # use the aerodynamic model in the controllers
		self.a_max = 4.0                    # m/s^2, limit of the commanded acceleration, None = off
		self.theta_penalty = 2.0            # N^2/rad^2, prefers attitudes close to the current one
		self.alpha = 0.0
		self.airspeed = 0.0
		self.L = 0.0
		self.D = 0.0
		self.M_a = 0.0

	# --- Aerodynamics ---
	def coefficients(self, alpha):
		# Linear lift before stall, flat plate after; sigma blends the two
		sigma = 1.0 / (1.0 + math.exp(-self.stall_sharpness * (abs(alpha) - self.alpha_stall)))
		CL = (1 - sigma) * self.CL_alpha * alpha + sigma * math.sin(2 * alpha)
		CD = self.CD_0 + 2 * math.sin(alpha) ** 2
		return CL, CD

	def aero_at(self, theta, vx, vz):
		"""Aerodynamic force (world) and moment for attitude theta and velocity (vx, vz).
		Returns F_x, F_z, M_y, alpha, V, L, D."""
		V = math.hypot(vx, vz)
		if V < 1e-6:
			return 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0
		c, s = math.cos(theta), math.sin(theta)
		v_bx = c * vx - s * vz              # velocity in the body frame: R^T v
		v_bz = s * vx + c * vz
		alpha = math.atan2(v_bx, -v_bz)     # 0 when the air comes onto the leading edge (-z_B)
		CL, CD = self.coefficients(alpha)
		q_S = 0.5 * self.rho * V ** 2 * self.S
		L, D = q_S * CL, q_S * CD
		ex, ez = vx / V, vz / V             # unit velocity
		F_x = -D * ex + L * ez              # drag against v, lift along [e_z, -e_x]
		F_z = -D * ez - L * ex
		F_bx = c * F_x - s * F_z            # force across the chord
		M_y = self.z_ac * F_bx              # force applied at the aerodynamic centre (0, z_ac)
		return F_x, F_z, M_y, alpha, V, L, D

	def aero_wrench(self):
		F_x, F_z, M_y, self.alpha, self.airspeed, self.L, self.D = self.aero_at(self.theta, self.x_dot, self.z_dot)
		self.M_a = M_y
		return F_x, F_z, M_y

	# --- Control ---
	def rate_control(self):
		self.M_y_sp = self.K_p_theta_dot * (self.theta_dot_sp - self.theta_dot)
		if self.aero_comp:
			# feedforward: rotors cancel the aerodynamic moment
			self.M_y_sp -= self.aero_at(self.theta, self.x_dot, self.z_dot)[2]
		return self.T_z_sp, self.M_y_sp

	def force_error(self, theta, F_x, F_z):
		"""Rotors at attitude theta must add (F_x, F_z) - F_aero. They can only push
		along -z_B with 0 <= T <= T_max. Returns (T, squared force error in N^2)."""
		a = self.aero_at(theta, self.x_dot, self.z_dot)
		f_x, f_z = F_x - a[0], F_z - a[1]
		c, s = math.cos(theta), math.sin(theta)
		along = -s * f_x - c * f_z          # component along the thrust axis -z_B
		across = c * f_x - s * f_z          # component along x_B: rotors cannot give it
		T = max(along, 0.0)
		if self.u_max is not None:
			T = min(T, 2 * self.u_max)
		return T, across ** 2 + (along - T) ** 2

	def acceleration_control(self):
		n = math.hypot(self.a_x_sp, self.a_z_sp)
		if self.a_max is not None and n > self.a_max:
			# gentle transitions: limit the commanded acceleration
			self.a_x_sp *= self.a_max / n
			self.a_z_sp *= self.a_max / n
		if not self.aero_comp:
			return super().acceleration_control()
		# Required force from rotors + wing (gravity removed)
		F_x = self.m * self.a_x_sp
		F_z = self.m * (self.a_z_sp - self.g)
		# 1) coarse scan around the current attitude; the small penalty on the
		#    distance to theta picks the nearest of several equally good angles
		n, h = 72, 2 * math.pi / 72
		best, best_cost = self.theta, math.inf
		for i in range(n + 1):
			th = self.theta - math.pi + i * h
			cost = self.force_error(th, F_x, F_z)[1] + self.theta_penalty * (th - self.theta) ** 2
			if cost < best_cost:
				best, best_cost = th, cost
		# 2) refine by golden-section search on the force error alone
		lo, hi = best - h, best + h
		k = (math.sqrt(5) - 1) / 2
		for _ in range(40):
			a, b = hi - k * (hi - lo), lo + k * (hi - lo)
			if self.force_error(a, F_x, F_z)[1] < self.force_error(b, F_x, F_z)[1]:
				hi = b
			else:
				lo = a
		self.theta_sp = 0.5 * (lo + hi)
		self.T_z_sp = self.force_error(self.theta_sp, F_x, F_z)[0]
		return self.att_control()


def trim(ts, V, gamma=0.0, theta_guess=0.0):
	"""Steady flight at speed V along flight-path angle gamma (> 0 = climb):
	returns theta and thrust T. Uses the controller's force inversion."""
	ts.reset(theta=theta_guess, x_dot=V * np.cos(gamma), z_dot=-V * np.sin(gamma))
	ts.a_x_sp = ts.a_z_sp = 0.0
	ts.acceleration_control()
	return ts.theta_sp, ts.T_z_sp
