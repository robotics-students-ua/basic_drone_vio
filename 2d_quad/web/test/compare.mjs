// Replays the scenarios from reference.json (made by make_reference.py)
// through quad2d.js and checks that the JS port matches quad_2d.py.
// Run from 2d_quad/web/test:  node compare.mjs

import { readFileSync } from 'node:fs';
import { Quad2D } from '../sim/quad2d.js';

const TOL = 1e-6;

const ref = JSON.parse(readFileSync(new URL('./reference.json', import.meta.url)));
let failed = 0;

for (const sc of ref.scenarios) {
	const q = new Quad2D(sc.ctor);
	q.reset();
	q.setMode(sc.mode);
	Object.assign(q, sc.settings);
	const n = Math.round(ref.T_sim / q.dt);
	let maxErr = 0, worst = null;
	let row = 0;
	for (let i = 0; i < n; i++) {
		for (const [te, attr, value] of sc.events) {
			if (i === Math.round(te / q.dt)) q[attr] = value;
		}
		q.updateControl();
		q.step();
		if (i % ref.log_every === 0) {
			ref.fields.forEach((f, j) => {
				const err = Math.abs(q[f] - sc.log[row][j]);
				if (err > maxErr) { maxErr = err; worst = `${f} at t=${(i * q.dt).toFixed(2)}`; }
			});
			row++;
		}
	}
	const ok = maxErr < TOL;
	if (!ok) failed++;
	console.log(`${ok ? 'ok  ' : 'FAIL'} ${sc.name.padEnd(24)} max error ${maxErr.toExponential(2)}${ok ? '' : ` (${worst})`}`);
}

console.log(failed ? `${failed} scenario(s) differ` : 'JS matches Python');
process.exit(failed ? 1 : 0);
