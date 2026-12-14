# Real-robot stack for a Unitree G1 with HOMIE walking

These scripts run a Unitree G1 with **Dex1-1 grippers**, a **2-DOF head** and three cameras on top of
`decoupled_wbc`. The HOMIE policy walks the legs, and the upper body follows joint targets. The same stack is used for
PICO teleoperation, for recording demonstrations and for running a **pi0.5** policy.

## Scripts

| Script | Purpose |
|---|---|
| `launch_g1.sh` | One tmux session for the whole robot: gripper server, cameras, camera bridge and head node on the Jetson Orin; control page, control loop, teleoperation, recorder and policy client on the laptop. |
| `run_policy_homie.py` | Policy client. It sends the camera images and the robot state to an openpi policy server and publishes the returned actions to the control loop at 30 Hz. |
| `record_teleop_homie.py` | Records teleoperated episodes in the layout of the simulated datasets. |
| `robot_web.py` | Browser page with the cameras, head, grippers and body status (`http://localhost:8080`). |
| `homie_goal_publisher.py` | Replays a recorded episode through the control loop, in MuJoCo or open loop on the robot. |
| `record_state_50hz.py` | Records the joint state and the policy's targets at 50 Hz and reports how much each joint shakes. |

## Start

The laptop is on the robot's ethernet network, and the robot hangs on the gantry.

```bash
decoupled_wbc/scripts/launch_g1.sh start     # preflight checks, then every window
decoupled_wbc/scripts/launch_g1.sh status
decoupled_wbc/scripts/launch_g1.sh stop
```

The windows that move the robot (control loop, teleoperation, policy) are typed but not started. Start each one with
Enter when the robot is ready. The header of `launch_g1.sh` lists all windows and all settings.

## Run a pi0.5 policy

1. Start the policy server on a machine with a GPU. It is in the
   [openpi fork](https://github.com/Whole-Body-Control-Unitree-G1/openpi) (`docs/g1/README.md`):

   ```bash
   uv run scripts/serve_policy_rtc.py --policy.config <config> --policy.dir <checkpoint dir> --port 8000
   ```

2. Start the robot stack with the server and the checkpoint's norm stats:

   ```bash
   POLICY_HOST=<server host> POLICY_DIR=<folder with norm_stats.json> \
   PROMPT="Pick up the rubiks cube." decoupled_wbc/scripts/launch_g1.sh start
   ```

3. Start the control loop (window 6). Do **not** start the teleoperation window: the teleoperation loop and the policy
   client publish the same goal.
4. Start the policy client (window 11). Add `--dry-run` first to see the actions without moving the robot.

### Interface

- **Observation:** head, left wrist and right wrist images from the same moment; a 39-value state (29 body joints,
  2 grippers, 2 head joints, base velocity).
- **Action (28 values per step, 30 steps per chunk):** 7 HOMIE commands (walking velocity, base height, torso), 17 waist
  and arm joint targets, 2 grippers, 2 head joints.

### Execution modes

- **Asynchronous (default):** the robot keeps executing the current chunk while the next one is computed. Real-time
  chunking is on by default: the server continues the rows that are still executing. `--no-rtc` turns it off.
- **Synchronous (`--sync --execute N`):** execute the first N rows, then wait for the next chunk.

### Safety limits in the client

- Walking speed, base height and torso commands are clipped.
- Waist and arm targets are clipped inside the joint limits and limited in speed.
- The grippers move over `--grip-time` seconds, not in one step.
- Ctrl+C holds the current pose with zero walking command.

`run_policy_homie.py --help` lists every option. Each run writes a log (`.npz`) with the states, chunks and timing, and
the camera streams as `.mjpeg`.

## Record demonstrations

Window 8 of the launcher runs `record_teleop_homie.py`. On the PICO controller, A starts and saves an episode and B
discards it. The episodes are converted to a LeRobot dataset with the converter of the simulation code.
