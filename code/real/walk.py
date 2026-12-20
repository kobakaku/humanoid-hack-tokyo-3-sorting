"""Step or turn the G1 on the spot with Unitree's own gait (LocoClient velocity commands), while the caller keeps
commanding the upper body over rt/arm_sdk. Used by s5_place/exec_pick.py (--carry-walk) and s0a_connect/check_walk.py.

  loco = connect()                       # after ChannelFactoryInitialize (ArmSdkSender does it); raises if no answer
  done = move(loco, "step", -0.10, 0.10, tick, imu_yaw)   # 10 cm back at 0.10 m/s
  done = move(loco, "turn", -1.571, 0.30, tick, imu_yaw)  # 90 deg right at 0.30 rad/s

tick() is one control period of the caller: send the held arm, waist and gripper targets, then sleep. It runs the whole
time, so the arms hold while the legs walk. The walking service walks from these commands only in FSM 501: the 802 that the
remote's R2+A gives takes them with code 0 and does not move (s0a_connect/set_fsm.py switches). The distance is only as good
as the gait follows the commanded speed, so whatever depends on where the robot stands is measured again afterwards.
"""
import time

import numpy as np

CMD_EVERY, CMD_LASTS = 0.3, 0.6   # a velocity command lasts CMD_LASTS s: renewed every CMD_EVERY s [s]
TURN_TIME_MARGIN = 1.3            # the turn stops on the IMU yaw, or at this many times its nominal time
IMU_JUMP = 0.3                    # a yaw change larger than this between two reads is not a turn: the IMU is not used [rad]
NO_ANSWER = 3104                  # unitree_sdk2py RPC_ERR_CLIENT_API_TIMEOUT
WALK_FSM = 501                    # the FSM id in which the walking service follows SetVelocity


class Refused(Exception):
    """The walking service did not take a velocity command: the robot stands where it is."""


def connect(timeout=3.0):
    """LocoClient that answers, or RuntimeError. ChannelFactoryInitialize must have run."""
    from unitree_sdk2py.g1.loco.g1_loco_client import LocoClient
    loco = LocoClient()
    loco.SetTimeout(timeout)
    loco.Init()
    code, fsm = loco.GetFsmId()
    if code != 0:
        raise RuntimeError(f"the walking service does not answer ({'no answer' if code == NO_ANSWER else f'code {code}'}); "
                           "is the G1 in Regular mode (R2+A)?")
    loco.fsm_id = fsm
    return loco


def not_walking(loco):
    """None when loco's FSM id walks from velocity commands, else why not (to print before anything is sent)."""
    if loco.fsm_id == WALK_FSM:
        return None
    return (f"the walking service is in FSM {loco.fsm_id}, which takes velocity commands without walking: switch it with "
            f"python code/real/s0a_connect/set_fsm.py --go --fsm {WALK_FSM} (gantry, a person at the emergency stop)")


def wrap(a):
    return float(np.angle(np.exp(1j * a)))


def move(loco, kind, amount, speed, tick, imu_yaw=None, log=print):
    """kind "step": walk amount [m] straight (+ forward, - back); "turn": turn amount [rad] on the spot (+ left, - right),
    at speed [m/s or rad/s]. A turn stops when imu_yaw() has turned by amount, or at TURN_TIME_MARGIN times its time.
    -> what was done (m or rad): the IMU turn if it was used, else by time. Also returned through the exception's .done
    when tick() raises (a Stop) or the service refuses (Refused): StopMove() is always sent at the end."""
    sgn, T = float(np.sign(amount)), abs(amount) / speed
    y0 = imu_yaw() if (kind == "turn" and imu_yaw is not None) else None
    use_imu, y_prev, t_cmd, t0 = y0 is not None, y0, None, time.monotonic()
    try:
        while True:
            t = time.monotonic() - t0
            if use_imu:
                y = imu_yaw()
                if y is None or abs(wrap(y - y_prev)) > IMU_JUMP:
                    log(f"{kind}: the IMU yaw jumped or is missing: turning by time")
                    use_imu = False
                else:
                    y_prev = y
                    if sgn * wrap(y - y0) >= abs(amount):
                        break
            if t >= (T * TURN_TIME_MARGIN if use_imu else T):
                break
            if t_cmd is None or t - t_cmd >= CMD_EVERY:
                v = sgn * speed
                code = loco.SetVelocity(v if kind == "step" else 0.0, 0.0, v if kind == "turn" else 0.0, CMD_LASTS)
                t_cmd = t
                if code != 0:
                    raise Refused(f"the walking service refused the {kind} (code {code})")
            tick()
    except BaseException as e:
        e.done = _done(kind, amount, T, t0, y0, use_imu, imu_yaw)
        raise
    finally:
        loco.StopMove()
    done = _done(kind, amount, T, t0, y0, use_imu, imu_yaw)
    yaw = None if y0 is None or imu_yaw() is None else wrap(imu_yaw() - y0)
    log(f"{kind}: ended after {time.monotonic() - t0:.1f} s" + (f", IMU yaw {np.degrees(yaw):+.1f} deg" if yaw is not None else ""))
    return done


def _done(kind, amount, T, t0, y0, use_imu, imu_yaw):
    if kind == "turn" and use_imu and imu_yaw() is not None:
        return wrap(imu_yaw() - y0)
    return amount * min(1.0, (time.monotonic() - t0) / T)
