# Planar quad — web simulator

Browser port of `2d_quad/quad_2d.py` (plain ES modules, no build step).

- `sim/quad2d.js` — dynamics + cascaded controllers, mirrors `quad_2d.py`
- `sim/tailsitter2d.js` — quad with a wing: aerodynamics + force-inverting controller, mirrors `tailsitter_2d.py` (chapter 7)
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
#           &vehicle=tailsitter  &aero=off
```

## JS ↔ Python consistency test

`quad2d.js` / `tailsitter2d.js` must stay line-for-line mirrors of `quad_2d.py` /
`tailsitter_2d.py`. After changing any of them:

```bash
cd 2d_quad/web/test
python3 make_reference.py   # runs the Python models on 12 scenarios -> reference.json
node compare.mjs            # replays them in quad2d.js, fails if they differ by > 1e-6
```
