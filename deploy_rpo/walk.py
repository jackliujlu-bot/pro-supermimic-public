"""Blind walking policy (rpo-blind-locomotion, iter 8498 `policy_blind_still.onnx`) + safe switching between
walking and the SuperMimic stack (get-up / stand / dance / backflip).

Walking policy interface = roboparty_inference robots/rpo/configs/blind.yaml:
  frame = ang_vel(3) gravity_b(3) cmd(3) dof_pos-default(23) dof_vel(23) last_action(23), joints in Isaac order,
  10 frames frame-major (oldest first), target = default + 0.25 * action, same kp / kd / default pose as the
  SuperMimic policies (rpo_joint_params.json), so a switch never changes the PD gains.

Switching (WalkSupervisor wraps the UnifiedSupervisor; nothing in the get-up / dance path changes):

  MIMIC idle (standing, label "stand")
     | toggle_walk()  (gamepad Y / key w)
     v
  TO_WALK   tracker blends the standing pose -> the walking policy's default pose, then holds it still
     v      (the walking policy's observation history is fed every tick the whole time, as a shadow)
  FADE_IN   0.5 s: target = (1-w) tracker + w walk  (walk command forced to 0)
     v
  WALK      walk policy, joystick velocity (rate limited; zero when the stick data is stale)
     | toggle_walk() / a dance key (queued) / backflip refused
     v
  STOPPING  command ramps to 0, wait until the feet are still (or 3 s)
     v
  FADE_OUT  0.5 s: target = (1-w) walk(cmd 0) + w tracker; tracker reference = blend from the measured pose
     v      to the standing pose (the tracker's own history is shadow-fed during walking too)
  MIMIC     (a queued dance starts as soon as the stand is stable for 1 s)

  A fall while walking / stopping / fading -> the normal fall path (wait still -> interpolate -> get up).
"""
from __future__ import annotations

import time

import numpy as np

from rpo_stack import ACTION_SCALE, DEFAULT_Q, NJ, RobotState, _session, projected_gravity, sensor_terms, yaw_of

# Isaac joint order index i <-> logical (URDF / MJCF / robot.yaml) index USD2URDF[i]  (blind.yaml usd2urdf)
USD2URDF = np.array([0, 6, 12, 1, 7, 13, 18, 2, 8, 14, 19, 3, 9, 15, 20, 4, 10, 16, 21, 5, 11, 17, 22])
WALK_SCALE = 0.25
CLIP_CMD = np.array([[-0.4, 0.8], [-0.4, 0.4], [-0.8, 0.8]])  # blind.yaml clip_cmd (vx, vy, wz)


def _smooth(u):
  u = float(np.clip(u, 0.0, 1.0))
  return u * u * (3 - 2 * u)


class WalkPolicy:
  def __init__(self, onnx_path: str, history: int = 10):
    self.sess = _session(onnx_path)
    self.inp = self.sess.get_inputs()[0].name
    self.h = history
    self.buf: np.ndarray | None = None
    self.last_action = np.zeros(NJ, np.float32)  # Isaac order

  def _frame(self, s: RobotState, cmd, last_action):
    i = USD2URDF
    return np.concatenate([s.gyro, projected_gravity(s.quat), cmd, (s.q - DEFAULT_Q)[i], s.qd[i],
                           last_action]).astype(np.float32)

  def _push(self, f):
    self.buf = np.tile(f, (self.h, 1)) if self.buf is None else np.vstack([self.buf[1:], f])

  def observe(self, s: RobotState, applied_tgt: np.ndarray):
    """Shadow update while another policy is in control: last_action = the applied target expressed as a walk
    action, so the history the walking policy sees at hand-over is the real recent past."""
    la = np.clip((applied_tgt - DEFAULT_Q)[USD2URDF] / WALK_SCALE, -6.0, 6.0).astype(np.float32)
    self._push(self._frame(s, np.zeros(3), la))
    self.last_action = la

  def act(self, s: RobotState, cmd) -> np.ndarray:
    self._push(self._frame(s, np.asarray(cmd, np.float64), self.last_action))
    a = self.sess.run(None, {self.inp: self.buf.reshape(1, -1)})[0][0].astype(np.float32)
    self.last_action = a
    tgt = DEFAULT_Q.astype(np.float64).copy()
    tgt[USD2URDF] += WALK_SCALE * a
    return tgt


class WalkSupervisor:
  """Adds walking on top of a UnifiedSupervisor. Unknown attributes are forwarded to it, so run_rpo.py keeps
  using sup.events / sup.wants_damp / sup.tl / ... unchanged."""

  FADE_S = 0.5
  STOP_TIMEOUT_S = 3.0
  READY_HOLD_S = 0.6

  def __init__(self, inner, walk: WalkPolicy, heading_hold: bool = True):
    self.__dict__["inner"] = inner
    self.walk = walk
    self.heading_hold = heading_hold
    self.wmode = "MIMIC"
    self.cmd_user = np.zeros(3)
    self.cmd_t = -1e9  # wall-clock time of the last joystick / command update
    self.cmd_eff = np.zeros(3)
    self.pending_dance: str | None = None
    self._k = 0
    self._still = 0
    self._yaw_ref = None
    self._tilted = 0
    self._fade_from = None
    from rpo_stack import TermHistory
    self._trk_hist = TermHistory(inner.tracker.hist.h)  # shadow history for the tracker while walking
    self.last_walk_tgt = DEFAULT_Q.astype(np.float64).copy()

  def __getattr__(self, k):
    return getattr(self.__dict__["inner"], k)

  def __setattr__(self, k, v):
    if k in self.__dict__ or k in ("walk", "heading_hold", "wmode", "cmd_user", "cmd_t", "cmd_eff", "pending_dance",
                                   "_k", "_still", "_yaw_ref", "_tilted", "_fade_from", "_trk_hist", "last_walk_tgt"):
      self.__dict__[k] = v
    else:
      setattr(self.__dict__["inner"], k, v)

  # ---- status
  @property
  def walking(self) -> bool:
    return self.wmode != "MIMIC"

  def recovering(self) -> bool:
    return False if self.walking else self.inner.recovering()

  @property
  def idle(self) -> bool:
    return (not self.walking) and self.inner.idle

  def diag(self, s):
    if self.walking:
      return (f"walk={self.wmode} cmd={np.round(self.cmd_eff, 2).tolist()} up={self.inner.upright_cos(s):.3f} "
              f"gyro={np.abs(s.gyro).max():.2f} qd={np.abs(s.qd).max():.2f}")
    return self.inner.diag(s)

  def _ev(self, msg):
    self.inner.events.append((self.inner.time, msg))

  # ---- commands
  def set_cmd(self, vx, vy, wz, now=None):
    self.cmd_user = np.clip(np.array([vx, vy, wz], np.float64), CLIP_CMD[:, 0], CLIP_CMD[:, 1])
    self.cmd_t = time.time() if now is None else now

  def toggle_walk(self, s) -> str:
    if self.wmode == "MIMIC":
      if not self.inner.idle or self.inner.stable_ticks < int(1.0 / self.inner.dt):
        return "refused (not standing still yet)"
      tl = self.inner.tl
      tl.truncate()
      tl.append_blend(DEFAULT_Q.astype(np.float64), self.inner.stand_quat,
                      self.inner._blend_time(tl.q[-1], DEFAULT_Q), label="prewalk")
      tl.append_blend(DEFAULT_Q.astype(np.float64), self.inner.stand_quat, self.READY_HOLD_S, label="walk_ready")
      self.wmode, self._k, self._still = "TO_WALK", 0, 0
      self._ev("walk:requested->TO_WALK")
      return "switching to walking"
    if self.wmode in ("WALK", "FADE_IN"):
      self._begin_stop("walk:stop")
      return "stopping, switching to stand / dance"
    return "busy switching"

  def _begin_stop(self, why):
    self.wmode, self._k, self._still = "STOPPING", 0, 0
    self._ev(f"{why}->STOPPING")

  def request_dance(self, name, s) -> bool:
    if self.wmode in ("WALK", "FADE_IN"):
      self.pending_dance = name
      self._begin_stop(f"dance:{name} queued")
      return True
    if self.wmode == "TO_WALK":
      return False
    if self.walking:  # STOPPING / FADE_OUT: dance as soon as the stand is stable
      self.pending_dance = name
      return True
    return self.inner.request_dance(name, s)

  def request_flip(self, s) -> bool:
    return False if self.walking else self.inner.request_flip(s)

  def stop_dance(self) -> bool:
    self.pending_dance = None
    return False if self.walking else self.inner.stop_dance()

  # ---- helpers
  def _fall(self, s) -> bool:
    self._tilted = self._tilted + 1 if self.inner.upright_cos(s) < self.inner.cos_fall else 0
    return self._tilted >= self.inner.fall_hold

  def _to_fall_path(self, s, last_action_tracker):
    self.wmode = "MIMIC"
    self.pending_dance = None
    self._ev("walk:fall_detected")
    self.inner.mode = "TRACK"
    self.inner._down(s, last_action_tracker, "fall_detected")

  def _shadow_tracker(self, s, tgt):
    la = ((tgt - DEFAULT_Q) / ACTION_SCALE).astype(np.float32)
    self._trk_hist.push(sensor_terms(s, la))
    return la

  def _cmd(self, s):
    """Rate-limited user command; zero when the stick data is older than 0.5 s (deadman)."""
    u = self.cmd_user if (time.time() - self.cmd_t) < 0.5 else np.zeros(3)
    if self.wmode != "WALK":
      u = np.zeros(3)
    step = np.array([1.2, 1.2, 2.5]) * self.inner.dt  # m/s^2, m/s^2, rad/s^2
    self.cmd_eff = self.cmd_eff + np.clip(u - self.cmd_eff, -step, step)
    c = self.cmd_eff.copy()
    if self.heading_hold:  # IMU yaw loop while translating without a turn command (rpo-blind-locomotion README)
      if abs(c[2]) < 1e-3 and np.abs(c[:2]).max() > 0.05:
        if self._yaw_ref is None:
          self._yaw_ref = yaw_of(s.quat)
        err = (self._yaw_ref - yaw_of(s.quat) + np.pi) % (2 * np.pi) - np.pi
        c[2] = float(np.clip(1.0 * err, -0.5, 0.5))
      else:
        self._yaw_ref = None
    return c

  # ---- control step
  def step(self, s: RobotState) -> np.ndarray:
    inn = self.inner
    if self.wmode == "MIMIC":
      tgt = inn.step(s)
      self.walk.observe(s, tgt)
      if self.pending_dance and inn.mode == "TRACK" and inn.idle and inn.stable_ticks >= int(1.0 / inn.dt):
        name, self.pending_dance = self.pending_dance, None
        inn.request_dance(name, s)
      if inn.mode != "TRACK":
        self.pending_dance = None
      return tgt

    inn.time += inn.dt
    self._k += 1
    if self.wmode == "TO_WALK":
      if inn.mode != "TRACK" or not inn.tl.label[-1] == "walk_ready":  # fell / re-planned on the way
        self.wmode = "MIMIC"
        self._ev("walk:aborted (tracker re-planned)")
        return self.step_mimic_only(s)
      tgt = inn.step(s)
      self.walk.observe(s, tgt)
      if inn.mode != "TRACK":
        self.wmode = "MIMIC"
        return tgt
      inn.time -= inn.dt  # inn.step already advanced the clock
      if inn.tl.cur_label == "walk_ready":
        steady = (inn.upright_cos(s) > 0.95 and np.abs(s.gyro).max() < 0.8 and np.abs(s.qd).max() < 2.0)
        self._still = self._still + 1 if steady else 0
        if self._still >= 10 or (inn.tl.at_end and self._still >= 3):
          self.wmode, self._k = "FADE_IN", 0
          self.cmd_eff[:] = 0.0
          self._ev("walk:ready->FADE_IN")
        elif inn.tl.at_end and self._k > int(4.0 / inn.dt):
          self.wmode = "MIMIC"
          inn.tl.truncate()
          inn.tl.append_blend(inn.stand_q, inn.stand_quat, inn.blend_s, label="stand")
          self._ev("walk:not_steady->MIMIC stand")
      return tgt

    if self.wmode == "FADE_IN":
      if self._fall(s):
        self._to_fall_path(s, inn.tracker.last_action)
        return self.step_mimic_only(s)
      t_tr = inn.tracker.act(s, inn.tl)
      inn.tl.advance()
      t_w = self.walk.act(s, np.zeros(3))
      w = _smooth(self._k / (self.FADE_S / inn.dt))
      tgt = (1 - w) * t_tr + w * t_w
      if self._k >= int(self.FADE_S / inn.dt):
        self.wmode, self._k = "WALK", 0
        self._yaw_ref = None
        self._ev("walk:WALK")
      self.last_walk_tgt = tgt
      self._shadow_tracker(s, tgt)
      inn.last_target = tgt
      return tgt

    if self.wmode in ("WALK", "STOPPING"):
      if self._fall(s):
        self._to_fall_path(s, self._shadow_tracker(s, self.last_walk_tgt))
        return self.step_mimic_only(s)
      cmd = self._cmd(s)
      tgt = self.walk.act(s, cmd)
      self.last_walk_tgt = tgt
      self._shadow_tracker(s, tgt)
      inn.last_target = tgt
      if self.wmode == "STOPPING":
        stopped = np.abs(self.cmd_eff).max() < 1e-3
        still = stopped and np.abs(s.gyro).max() < 0.6 and np.abs(s.qd).max() < 1.5 and inn.upright_cos(s) > 0.95
        self._still = self._still + 1 if still else 0
        if self._still >= int(0.4 / inn.dt) or (stopped and self._k > int(self.STOP_TIMEOUT_S / inn.dt)
                                                 and inn.upright_cos(s) > 0.9):
          self._begin_fade_out(s)
      return tgt

    if self.wmode == "FADE_OUT":
      if self._fall(s):
        self._to_fall_path(s, inn.tracker.last_action)
        return self.step_mimic_only(s)
      t_w = self.walk.act(s, np.zeros(3))
      inn.time -= inn.dt
      t_tr = inn.step(s)  # tracker + its own fall / divergence checks; advances the reference
      if inn.mode != "TRACK":
        self.wmode = "MIMIC"
        return t_tr
      w = _smooth(self._k / (self.FADE_S / inn.dt))
      tgt = (1 - w) * t_w + w * t_tr
      inn.last_target = tgt
      if self._k >= int(self.FADE_S / inn.dt):
        self.wmode = "MIMIC"
        self._ev("walk:done->MIMIC")
      return tgt
    raise RuntimeError(self.wmode)

  def _begin_fade_out(self, s):
    inn = self.inner
    q_now = s.q.astype(np.float64)
    inn.tl.reset_pose(q_now, s.quat.astype(np.float64), label="blend")
    inn.tl.append_blend(inn.stand_q, inn.stand_quat, inn._blend_time(q_now, inn.stand_q), label="stand")
    la = ((self.last_walk_tgt - DEFAULT_Q) / ACTION_SCALE).astype(np.float32)
    inn.tracker.start(s, inn.tl, last_action=la)
    if self._trk_hist.buf is not None:  # the tracker sees the real recent past, not a tiled single frame
      inn.tracker.hist.buf = {k: v.copy() for k, v in self._trk_hist.buf.items()}
    inn.mode, inn._ticks, inn.stable_ticks = "TRACK", 0, 0
    inn._bad = inn._tilted = 0
    inn._flip_active = False
    self.wmode, self._k = "FADE_OUT", 0
    self._ev("walk:stopped->FADE_OUT")

  def step_mimic_only(self, s):
    """Same tick, now in the mimic stack (after a fall / abort)."""
    self.inner.time -= self.inner.dt
    tgt = self.inner.step(s)
    self.walk.observe(s, tgt)
    return tgt
