# Planar quad — web simulator

Browser port of `2d_quad/quad_2d.py` (plain ES modules, no build step).

- `sim/quad2d.js` — dynamics + cascaded controllers, mirrors `quad_2d.py`
- `sim/world.js` — fixed-step clock, ground contact, pilot input per mode
- `sim/vision.js` — downward camera, stripe-edge landmarks, Gauss–Newton pose (mirrors `vision_1.py`, chapter 6)
- `sim/render.js` — canvas drawing (world view + 1D camera image)
- `sim/main.js` — keyboard / touch UI and the animation loop

ES modules do not load from `file://`, so serve the folder:

```bash
cd 2d_quad/web
python3 -m http.server 8000
# open http://localhost:8000/sim/
# optional: ?mode=crash|acro|stab|acceleration|velocity|position
#           &vision=on  &wind=1.0  &ki=0.3  &motors=on  &tilt=on
```

## JS ↔ Python consistency test

`quad2d.js` must stay a line-for-line mirror of `quad_2d.py`. After changing either:

```bash
cd 2d_quad/web/test
python3 make_reference.py   # runs quad_2d.py on 8 scenarios -> reference.json
node compare.mjs            # replays them in quad2d.js, fails if they differ by > 1e-6
```
