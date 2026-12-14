# Unitree G1 real-robot stack: teleoperation, recording and pi0.5 inference

This folder contains the scripts that operate a Unitree G1 with **Dex1-1 grippers**, a **2-DOF head** and
**three cameras**. The scripts use `decoupled_wbc`: the HOMIE policy controls the legs, and the upper body follows
joint targets.

One command starts the full robot. You can then do one of these tasks:

- Teleoperate the robot with a PICO headset.
- Record demonstrations.
- Let a pi0.5 policy control the robot.

## Contents

1. [System overview](#system-overview)
2. [Requirements](#requirements)
3. [Setup](#setup)
4. [Start and stop](#start-and-stop)
5. [What the launcher starts](#what-the-launcher-starts)
6. [Teleoperate and record](#teleoperate-and-record)
7. [Run a pi0.5 policy](#run-a-pi05-policy)
8. [Settings](#settings)
9. [Scripts](#scripts)
10. [Troubleshooting](#troubleshooting)
11. [Related repositories](#related-repositories)

## System overview

The system has three computers. The Jetson Orin in the robot runs the device drivers. The laptop runs the control
loop in a Docker container. A GPU workstation runs the policy server.

```mermaid
flowchart LR
    subgraph HW["Robot hardware"]
        GR["Dex1-1 grippers"]
        HM["Head motors (2-DOF)"]
        ZED["ZED Mini (head)"]
        D405["2 x D405 (wrists)"]
        BODY["29 body motors + IMU"]
    end

    subgraph ORIN["Jetson Orin (in the robot)"]
        W1["1 grippers<br/>dex1_1_gripper_server"]
        W4["4 head<br/>head_control_node"]
        W2["2 cameras<br/>camera drivers"]
        W3["3 bridge<br/>head_zmq_bridge"]
    end

    subgraph LAPTOP["Laptop (Docker container)"]
        W6["6 control<br/>run_g1_control_loop.py<br/>HOMIE legs + upper-body targets"]
        W5["5 page<br/>robot_web.py<br/>localhost:8080"]
        W7["7 teleop<br/>PICO teleoperation loop"]
        W8["8 record<br/>record_teleop_homie.py"]
        W9["9 video<br/>stereo view to the headset"]
        W11["11 policy<br/>run_policy_homie.py"]
    end

    subgraph GPU["GPU workstation"]
        SRV["openpi policy server<br/>serve_policy_rtc.py"]
    end

    PICO["PICO headset"]

    GR <--> W1
    HM <--> W4
    ZED --> W2
    D405 --> W2
    W2 --> W3

    W6 <-->|"motor commands and joint states"| BODY
    W6 -->|"gripper commands"| W1
    W3 -->|"camera sets, ZMQ 5555"| W5
    W3 -->|"camera sets, ZMQ 5555"| W8
    W3 -->|"camera sets, ZMQ 5555"| W11
    W3 -->|"stereo view, ZMQ 5559"| W9
    W9 --> PICO
    PICO --> W7

    W7 -->|"control goal"| W6
    W7 -->|"head target"| W4
    W11 -->|"control goal"| W6
    W11 -->|"head target"| W4
    W11 <-->|"websocket 8000"| SRV
```

The numbers in the boxes are the tmux window numbers of the launcher.

Data flow:

- **Grippers.** The gripper server on the Orin controls the two Dex1-1 grippers. The control loop sends the gripper
  commands (`rt/dex1/left/cmd`, `rt/dex1/right/cmd`).
- **Head.** The head node on the Orin controls the two head motors. It receives `head/target` and publishes
  `head/state`.
- **Cameras.** The camera drivers publish the images of the ZED Mini and the two D405 cameras. The bridge sends the
  three images of the same moment as one set. Thus the policy does not get images from different moments.
- **Body.** The control loop on the laptop reads the joint states (`rt/lowstate`) and sends the motor commands
  (`rt/lowcmd`). The HOMIE policy calculates the leg commands. The upper body follows the targets of the control goal.
- **Control goal.** The teleoperation loop **or** the policy client publishes the control goal. Do not run the two at
  the same time.

## Requirements

**Robot**

- Unitree G1 (29 DOF) with a Jetson Orin.
- Two Dex1-1 grippers with the gripper service (`~/dex1_1_service`) on the Orin.
- 2-DOF head with its U2D2 adapter. The head software is in the
  [G1-Head-Control](https://github.com/Whole-Body-Control-Unitree-G1/G1-Head-Control) repository.
- ZED Mini in the head and one RealSense D405 on each wrist, with their ROS 2 drivers on the Orin.
- ROS 2 Humble with CycloneDDS on the Orin.

**Laptop**

- Ubuntu with `tmux` and Docker.
- The Docker image `nvgear/gr00t_wbc:latest`.
- An ethernet connection to the robot with a static address in `192.168.123.x`.
- SSH login to the Orin with a key (no password).
- The `openpi_client` package from the
  [openpi fork](https://github.com/Whole-Body-Control-Unitree-G1/openpi/tree/kjs-g1-lerobot-port) (for policy
  inference only).

**GPU workstation** (for policy inference only)

- The openpi fork with a trained checkpoint.

**PICO headset** (for teleoperation only)

- The XRoboToolkit application.

## Setup

1. Clone this repository on the laptop and pull the Docker image:

   ```bash
   docker pull nvgear/gr00t_wbc:latest
   ```

2. Connect the laptop to the robot ethernet. Set a static address, for example `192.168.123.222/24`.
3. Make sure that `ssh unitree@192.168.123.164` works without a password.
4. Set the environment variables that are different on your system. See [Settings](#settings). The most important
   ones are `IFACE` (the ethernet port of the laptop) and `HEADCTRL` (the path of the head software).

## Start and stop

Hang the robot on the gantry before you start.

```bash
decoupled_wbc/scripts/launch_g1.sh start     # do the checks, then start all windows
decoupled_wbc/scripts/launch_g1.sh status    # show what is in operation
decoupled_wbc/scripts/launch_g1.sh stop      # stop all windows and close the session
```

`start` does these steps:

1. **Checks.** It makes sure that the ethernet address is correct, the Orin answers, no old process runs on the Orin,
   the head adapter and the gripper serial hub are connected, and port 8080 is free. If a check fails, the launcher
   stops and tells you the cause.
2. **Container.** It starts the Docker container if the container does not run.
3. **Network.** It sets ROS 2 on the two computers to use only the robot ethernet.
4. **Windows.** It opens one tmux session with one window for each program.

## What the launcher starts

| Window | Name | Computer | Program | Starts |
|---|---|---|---|---|
| 1 | grippers | Orin | Dex1-1 gripper server | automatically |
| 2 | cameras | Orin | ZED Mini and D405 drivers | automatically |
| 3 | bridge | Orin | Camera bridge (sets of three images, ZMQ port 5555) | automatically |
| 4 | head | Orin | Head node. It waits until the gripper server is ready. | automatically |
| 5 | page | Laptop | Control page, `http://localhost:8080` | automatically |
| 6 | control | Laptop | Control loop (HOMIE legs, upper-body targets) | when you push Enter |
| 7 | teleop | Laptop | PICO teleoperation loop | when you push Enter |
| 8 | record | Laptop | Demonstration recorder | when you push Enter |
| 9 | video | Laptop | Stereo camera view to the PICO headset | automatically |
| 10 | voice | Laptop | Speaks the events (teleoperation on, recording, saved) | automatically |
| 11 | policy | Laptop | pi0.5 policy client | when you push Enter |

The windows that move the robot (6, 7 and 11) contain the command, but they do not start it. This is a safety
function: you start each one when the robot is ready.

Change the window with `Ctrl+b` and the window number. The gripper server asks for the `sudo` password of the Orin in
window 1.

The control page shows the cameras, the head, the grippers and the body status. All status lights are green
approximately 20 seconds after the start.

## Teleoperate and record

1. Start the launcher.
2. Put the robot in debug mode. Then push Enter in window 6 (control).
3. Start the XRoboToolkit application in the headset. Look straight ahead. Then push Enter in window 7 (teleop).
4. Push Enter in window 8 (record).

Controller functions:

| Input | Function |
|---|---|
| Joysticks | Walk |
| Left menu + right trigger | Teleoperation on / pause. Pause moves the arms to the home position, opens the grippers and levels the head. |
| Right stick click | Set the head zero position again |
| A | Start an episode. Push A again to save it. |
| B | Discard the episode |

Save the episode (A) before you pause. If you pause first, the recorder also records the motion to the home position.

The episodes are saved in `$DATA/$TASK`. Their layout is the same as the layout of the simulated datasets.

## Run a pi0.5 policy

1. Start the policy server on the GPU workstation. The server is in the openpi fork (`docs/g1/README.md`):

   ```bash
   uv run scripts/serve_policy_rtc.py --policy.config <config> --policy.dir <checkpoint dir> --port 8000
   ```

2. Start the launcher with the server address and the folder that contains the `norm_stats.json` of the checkpoint:

   ```bash
   POLICY_HOST=<server host> POLICY_DIR=<folder with norm_stats.json> \
   PROMPT="Pick up the rubiks cube." decoupled_wbc/scripts/launch_g1.sh start
   ```

3. Push Enter in window 6 (control). Do **not** start window 7 (teleop).
4. Go to window 11 (policy). Add `--dry-run` to the command for the first test: the client then shows the actions
   and does not move the robot.
5. Push Enter to start the client. Push Enter again to start the policy. `Ctrl+C` stops the policy: the robot holds its
   position and does not walk.

### Policy interface

| | Content |
|---|---|
| Images | Head, left wrist, right wrist. The three images are from the same moment. |
| State (39 values) | 29 body joints, 2 grippers, 2 head joints, base velocity |
| Action (28 values for each step) | 7 HOMIE commands (walk velocity, base height, torso), 17 waist and arm joint targets, 2 grippers, 2 head joints |

One reply of the server contains 30 steps (1 second). The client sends the steps to the control loop at 30 Hz.

### Execution modes

- **Asynchronous (default).** The robot continues with the current steps while the server calculates the next ones.
  Real-time chunking is on: the new steps continue the steps that the robot does at that time. `--no-rtc` sets it to
  off.
- **Synchronous (`--sync --execute N`).** The robot does the first N steps. Then it waits for the next reply.

### Safety limits in the client

- The client limits the walk velocity, the base height and the torso commands.
- The client keeps the waist and arm targets in the joint limits and limits their speed.
- The grippers move during `--grip-time` seconds, not in one step.

`run_policy_homie.py --help` shows all options. Each run saves a log file (`.npz`) with the states, the actions and
the timing. It also saves the camera streams (`.mjpeg`).

## Settings

Set these environment variables before you start the launcher.

| Variable | Default | Function |
|---|---|---|
| `ROBOT` | `unitree@192.168.123.164` | SSH address of the Orin |
| `IFACE` | `enp0s31f6` | Ethernet port of the laptop on the robot network |
| `ORIN_IFACE` | `enP8p1s0` | Ethernet port of the Orin on the robot network |
| `HEADCTRL` | `~/wbcG1/headControl` | Path of the head software |
| `DATA` | `~/wbcG1/real_data` | Folder for the recorded episodes and the policy logs |
| `TASK` | `cube_right` | Name of the episode folder |
| `PROMPT` | `Pick up the rubiks cube.` | Instruction for the recorder and the policy |
| `HEIGHT` | `0.74` | Base height command at the start of teleoperation (m) |
| `POLICY_HOST` | a lab server | Address of the policy server. Set it for your system. |
| `POLICY_DIR` | a local folder | Folder that contains `norm_stats.json`. Set it for your checkpoint. |
| `POLICY_ARGS` | empty | More options for the policy client, for example `--sync --execute 25` |
| `OPENPI_CLIENT` | `~/wbcG1/openpi/packages/openpi-client/src` | Path of the `openpi_client` package |
| `VOICE` | `1` | `0` sets the voice window to off |
| `VIDEO_BITRATE` | `3000000` | Bit rate of the headset video. Decrease it if the wifi is weak. |
| `SESSION`, `CONTAINER`, `IMAGE` | `g1`, `g1_wbc`, `nvgear/gr00t_wbc:latest` | Names of the tmux session, the container and the image |

## Scripts

| Script | Function |
|---|---|
| `launch_g1.sh` | Starts and stops the full robot in one tmux session. |
| `run_policy_homie.py` | Policy client. It sends the images and the state to the policy server and gives the actions to the control loop. |
| `record_teleop_homie.py` | Records teleoperated episodes. |
| `robot_web.py` | Control page with the cameras, head, grippers and body status. |
| `homie_goal_publisher.py` | Replays a recorded episode through the control loop (MuJoCo or real robot). |
| `record_state_50hz.py` | Records the joint states at 50 Hz and shows how much each joint shakes. |

## Troubleshooting

| Message or symptom | Cause and correction |
|---|---|
| `... has no 192.168.123.x address` | The robot ethernet is not connected, or the laptop has no static address. |
| `cannot ssh to ...` | The robot is off, or the SSH key login is not set. |
| `already running on the Orin` | Old processes run on the Orin. Use `launch_g1.sh stop`, or stop them manually. |
| `the Orin user cannot write the head port` | The udev rule of the head adapter is not active. The launcher shows the commands that correct it. |
| `port 8080 on the laptop is in use` | An old control page runs. Stop it. |
| The headset shows no image | The camera bridge does not publish the stereo view. `launch_g1.sh status` shows the state of port 5559. |

## Related repositories

- [openpi fork](https://github.com/Whole-Body-Control-Unitree-G1/openpi/tree/kjs-g1-lerobot-port): training and the
  policy server.
- [G1-Head-Control](https://github.com/Whole-Body-Control-Unitree-G1/G1-Head-Control): the 2-DOF head.
- [GR00T-WholeBodyControl](https://github.com/NVlabs/GR00T-WholeBodyControl): the upstream repository.
