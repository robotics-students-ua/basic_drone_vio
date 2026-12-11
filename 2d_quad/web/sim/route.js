// The classroom route is fixed in the world frame (x increases, z is NED).
export const LESSON_ROUTE = [
	[0, -100], [130, -100], [205, -103], [275, -110], [340, -114], [410, -110],
	[475, -103], [540, -96], [605, -93], [670, -97], [740, -100], [840, -100],
];

const MAX_CLIMB_RATE = 5; // m/s for direct waypoint steering
const MIN_WAYPOINT_TIME = 2; // s, bounds corrections close to a waypoint
const MIN_LOOKAHEAD = 35; // m, even during the cruise handoff
const LOOKAHEAD_TIME = 4; // s along the route at the current speed

function pointAhead(index, x, distance) {
	// Walk along the polyline from the aircraft's x station.
	for (let i = index; i < LESSON_ROUTE.length; i++) {
		const [x0, z0] = LESSON_ROUTE[i - 1];
		const [x1, z1] = LESSON_ROUTE[i];
		const length = Math.hypot(x1 - x0, z1 - z0);
		const start = Math.max(0, (x - x0) / (x1 - x0));
		const fraction = start + distance / length;
		if (fraction <= 1) return [x0 + (x1 - x0) * fraction, z0 + (z1 - z0) * fraction];
		distance -= (1 - start) * length;
	}
	return LESSON_ROUTE.at(-1);
}

export function followLessonRoute(aircraft, method, speed) {
	const index = LESSON_ROUTE.findIndex(([x], i) => i > 0 && x > aircraft.x);
	if (index < 0) return null;
	if (method === 'waypoint') {
		const point = LESSON_ROUTE[index];
		const [x, z] = point;
		const timeToWaypoint = Math.max((x - aircraft.x) / speed, MIN_WAYPOINT_TIME);
		const climbRate = (z - aircraft.z) / timeToWaypoint;
		aircraft.setMode('velocity');
		aircraft.z_dot_sp = Math.max(-MAX_CLIMB_RATE, Math.min(MAX_CLIMB_RATE, climbRate));
		aircraft.x_dot_sp = Math.sqrt(speed ** 2 - aircraft.z_dot_sp ** 2);
		return point;
	}

	// Coulter's pure pursuit geometry, using the flight-path direction as the
	// tangent to the arc. The lookahead point is sampled along the fixed route.
	const airspeed = Math.hypot(aircraft.x_dot, aircraft.z_dot);
	const point = pointAhead(index, aircraft.x, Math.max(MIN_LOOKAHEAD, LOOKAHEAD_TIME * airspeed));
	const [x, z] = point;
	const dx = x - aircraft.x, dz = z - aircraft.z;
	const ux = airspeed > 1e-6 ? aircraft.x_dot / airspeed : 1;
	const uz = airspeed > 1e-6 ? aircraft.z_dot / airspeed : 0;
	const lateral = ux * dz - uz * dx;
	// Bound the curvature gain as the lookahead point reaches the end of the route.
	const distanceSquared = Math.max(dx * dx + dz * dz, MIN_LOOKAHEAD ** 2);
	const normalAccel = 2 * airspeed ** 2 * lateral / distanceSquared;
	const forwardAccel = aircraft.k_p_v * (speed - airspeed);
	aircraft.setMode('acceleration');
	aircraft.a_x_sp = forwardAccel * ux - normalAccel * uz;
	aircraft.a_z_sp = forwardAccel * uz + normalAccel * ux;
	return point;
}
