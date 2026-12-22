# Executable motion prototypes

Run from this directory with Python 3.11, NumPy and SciPy. The examples here describe the input contracts. No motion data, rig calibration or weights are distributed with the code.

```bash
python -m unittest test_runtime.py
python runtime.py scene.json --offsets body24.txt --out motion.npz
python runtime.py edit.json --source take.npz --out walk.npz
```

## Body24 scene

Supply a 24 by 3 table of parent-local offsets in metres for the hierarchy in scene.py. Body24 uses an X-directed bone axis and a Y-up world. Local positive X points left on the character. Use an actor-specific rig. This example has two hands on a box.

```json
{
  "frames": 60, "fps": 30,
  "root": [[0, 0, 0.94, 0]],
  "body": [[0, 0, 8, 0]],
  "feet": [[[0, 0.13, 0.073, 0]], [[0, -0.13, 0.073, 0]]],
  "arms": [[[0, 0.25, 0, 0.32]], [[0, -0.25, 0, 0.32]]],
  "objects": {
    "load": {"type":"box", "size":[0.5,0.25,0.2], "grip_z":-0.1,
             "angles":[[0,0,0]], "offset":[[0,0,0.1,0.46]]}
  },
  "links": [
    {"hand":"L","object":"load","anchor":"L","kind":"point","frames":[0,59]},
    {"hand":"R","object":"load","anchor":"R","kind":"point","frames":[0,59]}
  ]
}
```

Knots use a zero-based frame index followed by values. Endpoints are inclusive. Body channels are world yaw, forward pitch and spine twist in degrees. Feet are world ankle positions in L,R order. Free wrist positions use the root origin and yaw. A box center follows the requested root plus a world-space offset, with optional additional local center_z displacement. Box angles are yaw and roll. The side anchors are located at half width and grip_z. A hinge takes a pivot xyz, radius, yaw knots and vertical latch displacement knots. Its lever anchor starts along local negative X. A rigid link adds a constant relative wrist orientation using grip_xyz in extrinsic XYZ degrees. Only one link per wrist is supported.

The optional grip_range authorizes varying the elbow hints and sampling from the requested grip_z toward the lower bound. The placement value movable_start allows a whole path shift in Z. The approach mode requires approach_frames and adjusts the route between those two frames and the first landing on each side. Omit both permissions to keep the path and grip fixed. The output stores the resolved program. The feasibility test checks joint targets and line segments to the wrists against proxy volumes at sampled frames. It omits skin, digits, self-collision and dynamics.

## Vicon73 reference edit

```json
{
  "source":"take",
  "keep":{"subtree":"Spine","frame":"travel","clock":"source","fingers":"local","face":"if_present"},
  "replace":{"layer":"locomotion","op":"walk","speed":1,"heading":0,"step_hz":2,"phase":0.4},
  "solve":{"stance":"stick","waist_budget_deg":40}
}
```

Input NPZ fields are xyz [T,73,3], g [T,73,3,3] world rotations, times [T] in seconds, parents [73], body [24] mapping into the native rig, and optional face [T,C]. Supply the exact Vicon73 ordering checked by load_source. Output fields include root, local_rot, xyz, times, parents, offsets, stance, anchors and optional face. Edit inputs and scene inputs use different rig adapters. Combining constraints across adapters is unsupported.

A constant heading in degrees rotates the protected action with the travel direction. At zero heading the walk follows +Z. The upper subtree keeps its source rotations in this frame and its source positions relative to Spine. The pelvis and absolute path can change. The solver bounds the change to the source local Spine rotation, which can still be substantial. The compatibility check rejects large pelvis deviations or leg jumps as a heuristic. It cannot verify balance, anatomical limits, task meaning or weapon contact.

Optional sparse curves use seconds. A finger_curve such as {"joint":29,"axis":0,"keys":[[0.2,0],[0.4,15],[0.7,0]]} releases one local rotation and applies a relative angle in degrees. An expression override such as {"channel":2,"keys":[[0.2,0],[0.4,0.95],[0.7,0]]} replaces that channel on the interval only. A scene without a source can provide face_curves mapping channel names to pairs of time and value. No stream is created by default. The runtime has no learned face or grasp synthesis.

## Long-sequence Vicon73 flow

See [the tensor contracts and sampling design](LONG_FLOW.md) for the PyTorch 2.6 implementation, training losses, exact local attention context, style conditioning and editing. Run `python -m unittest test_long_flow` for synthetic tests. Training data and trained checkpoints are separate.
