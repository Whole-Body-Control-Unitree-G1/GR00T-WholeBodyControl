"""Record the G1 control loop's joint state and the policy's goal at 50 Hz, then summarize the shaking.

Runs in the decoupled_wbc container beside run_g1_control_loop.py (e.g. while run_policy_homie.py drives the robot).
Ctrl+C (or --seconds) stops; the recording is saved as .npz (t, q, dq of the whole robot model, and the last goal's
upper-body target) and, per waist / leg joint, the shake is printed: the RMS of the motion above --cutoff-hz and its
dominant frequency.

    python decoupled_wbc/scripts/record_state_50hz.py --out <data dir>/state50_$(date +%m%d_%H%M%S).npz
"""

from dataclasses import dataclass
from pathlib import Path
import time

import numpy as np
import tyro

from decoupled_wbc.control.main.constants import CONTROL_GOAL_TOPIC, STATE_TOPIC_NAME
from decoupled_wbc.control.robot_model.instantiation.g1 import instantiate_g1_robot_model
from decoupled_wbc.control.utils.ros_utils import ROSManager, ROSMsgSubscriber

JOINTS = ["waist_yaw_joint", "waist_roll_joint", "waist_pitch_joint",
          "left_hip_pitch_joint", "left_hip_roll_joint", "left_knee_joint", "left_ankle_pitch_joint",
          "right_hip_pitch_joint", "right_hip_roll_joint", "right_knee_joint", "right_ankle_pitch_joint"]  # fmt: skip


@dataclass
class Args:
    out: Path = Path("/tmp/state50.npz")
    seconds: float = 0.0
    """Stop after this long (0 = until Ctrl+C)."""
    cutoff_hz: float = 1.0
    """Motion below this frequency counts as deliberate (the policy's reach / lean), above it as shake."""


def shake(x, rate, cutoff):
    """RMS (deg) and dominant frequency (Hz) of x above the cutoff."""
    x = np.asarray(x) - np.mean(x)
    spec = np.fft.rfft(x)
    freqs = np.fft.rfftfreq(len(x), 1.0 / rate)
    spec[freqs < cutoff] = 0
    high = np.fft.irfft(spec, len(x))
    peak = freqs[int(np.argmax(np.abs(spec)))] if np.abs(spec).max() > 0 else 0.0
    return np.degrees(np.sqrt(np.mean(high**2))), peak


def main(args: Args):
    ROSManager(node_name="state_recorder_50hz")
    state_sub, goal_sub = ROSMsgSubscriber(STATE_TOPIC_NAME), ROSMsgSubscriber(CONTROL_GOAL_TOPIC)
    names = list(instantiate_g1_robot_model(waist_location="upper_body").joint_names)
    idx = [names.index(n) for n in JOINTS]
    t, q, dq, tau, goal, last_goal = [], [], [], [], [], None
    start, tick = time.monotonic(), time.monotonic()
    print(f"recording at 50 Hz -> {args.out} (Ctrl+C stops)", flush=True)
    try:
        while not args.seconds or time.monotonic() - start < args.seconds:
            s, g = state_sub.get_msg(), goal_sub.get_msg()
            if g is not None:
                last_goal = np.asarray(g["target_upper_body_pose"], np.float64)
            if s is not None:
                t.append(time.monotonic() - start)
                q.append(np.asarray(s["q"], np.float64))
                dq.append(np.asarray(s["dq"], np.float64))
                if s.get("tau_est") is not None:  # measured motor torques (Nm), whole robot model order
                    tau.append(np.asarray(s["tau_est"], np.float64))
                goal.append(last_goal if last_goal is not None else np.full(1, np.nan))
            tick += 0.02
            time.sleep(max(0.0, tick - time.monotonic()))
    except KeyboardInterrupt:
        pass
    if len(t) < 50:
        print("too few samples", flush=True)
        return
    q = np.array(q)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    width = max(len(x) for x in goal)
    goal = np.array([np.pad(x, (0, width - len(x)), constant_values=np.nan) for x in goal])
    tau = np.array(tau) if len(tau) == len(t) else np.zeros((0, len(names)))
    np.savez(args.out, t=np.array(t), q=q, dq=np.array(dq), tau_est=tau, goal_upper=goal, joint_names=np.array(names))
    if len(tau):  # arm pressing on the torso or the desk shows as a sustained high shoulder / elbow torque
        print("measured torque (Nm), right arm and waist: peak |tau| and mean |tau|", flush=True)
        for n in [x for x in names if x.startswith(("right_shoulder", "right_elbow", "waist"))]:
            j = names.index(n)
            print(f"  {n:28s} peak {np.abs(tau[:, j]).max():6.1f}  mean {np.abs(tau[:, j]).mean():6.1f}", flush=True)
    else:
        print("no tau_est in the state message: torques not recorded", flush=True)
    rate = (len(t) - 1) / (t[-1] - t[0])
    print(f"saved {len(t)} samples ({t[-1]:.1f} s, {rate:.1f} Hz) to {args.out}", flush=True)
    print(f"shake above {args.cutoff_hz} Hz per joint: RMS deg, dominant Hz", flush=True)
    for name, i in zip(JOINTS, idx):
        rms, peak = shake(q[:, i], rate, args.cutoff_hz)
        print(f"  {name:24s} {rms:6.2f} deg  {peak:5.1f} Hz", flush=True)


if __name__ == "__main__":
    main(tyro.cli(Args))
