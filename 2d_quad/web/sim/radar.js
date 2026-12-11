// Ground radar (chapter 8): measures range and elevation angle of the
// aircraft and of the target, with Gaussian noise, a few times a second.
//
//   d = p - p_radar,  R = |d|,  β = atan2(-d_z, d_x)   (elevation above the horizon)
//   R_m = R + σ_R n₁,  β_m = β + σ_β n₂
//   p_m = p_radar + R_m (cos β_m, -sin β_m)
//
// The position covariance follows from linearising the polar → Cartesian map:
//   P = J diag(σ_R², σ_β²) Jᵀ = σ_R² e_R e_Rᵀ + (R σ_β)² e_β e_βᵀ,
// with e_R along the line of sight and e_β across it. The ellipse is long
// across the beam (R σ_β grows with range) and short along it (σ_R).

export const RADAR = { x: -200, z: 0 }; // m, station on the ground behind the launch site
const PERIOD = 0.25;                    // s between measurements (4 Hz)

function gaussian() {
	let u = 0, v = 0;
	while (u === 0) u = Math.random();
	while (v === 0) v = Math.random();
	return Math.sqrt(-2 * Math.log(u)) * Math.cos(2 * Math.PI * v);
}

// Covariance [[a, b], [b, d]] of a point at range R, elevation β
function polarCovariance(R, beta, sigmaR, sigmaBeta) {
	const ex = Math.cos(beta), ez = -Math.sin(beta); // e_R
	const sR2 = sigmaR ** 2, sB2 = (R * sigmaBeta) ** 2;
	// e_β = (-ez, ex) ⊥ e_R
	return [
		[sR2 * ex * ex + sB2 * ez * ez, (sR2 - sB2) * ex * ez],
		[(sR2 - sB2) * ex * ez, sR2 * ez * ez + sB2 * ex * ex],
	];
}

export class Radar {
	constructor() {
		this.sigmaR = 3;      // m
		this.sigmaBetaDeg = 0.3; // °
		this.reset();
	}

	reset() {
		this.nextT = 0;
		this.aircraft = null; // { x, z, R, cov } of the last measurement
		this.target = null;
	}

	measure(x, z) {
		const dx = x - RADAR.x, dz = z - RADAR.z;
		const sigmaBeta = this.sigmaBetaDeg * Math.PI / 180;
		const R = Math.hypot(dx, dz) + this.sigmaR * gaussian();
		const beta = Math.atan2(-dz, dx) + sigmaBeta * gaussian();
		return {
			x: RADAR.x + R * Math.cos(beta),
			z: RADAR.z - R * Math.sin(beta),
			R,
			cov: polarCovariance(R, beta, this.sigmaR, sigmaBeta),
		};
	}

	// Called every simulation step; measures both objects every PERIOD seconds
	update(t, quad, target) {
		if (t < this.nextT) return;
		this.nextT = t + PERIOD;
		this.aircraft = this.measure(quad.x, quad.z);
		this.target = target ? this.measure(target.x, target.z) : null;
	}
}
