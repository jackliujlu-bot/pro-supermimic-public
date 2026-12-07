"""Keyboard for the running show controller (start_show.sh): one keypress = one command, no Enter.

  1 / 2 / 3   dance 1 / 2 / 3       (only while standing still; ignored during a dance or a get-up)
  4 or g      get up / engage       (only while damped)
  5           BACKFLIP              (only while standing still)
  s           stop the dance, stand
  space or x  DAMPING (emergency)   (always)
  q           quit this keyboard    (the controller keeps running; stop it with bash stop_show.sh)

Writes the keys to cmds.txt (the controller reads it) and prints the controller's status lines.
usage (on the robot, in the show directory): python3 keypad.py
"""
import os
import sys
import termios
import threading
import time
import tty

HERE = os.path.dirname(os.path.abspath(__file__))
CMDS = os.path.join(HERE, "cmds.txt")
KEYS = {"1": "1", "2": "2", "3": "3", "4": "g", "g": "g", "5": "5", "s": "s", " ": "x", "x": "x", "X": "x"}
QUIET = ("diag ", "ClientStub", "take sample")


def follow_log():
  run = open(os.path.join(HERE, "current_run")).read().strip()
  path = os.path.join(HERE, f"live_{run}.log")
  with open(path, errors="ignore") as f:
    f.seek(0, 2)
    while True:
      line = f.readline()
      if not line:
        time.sleep(0.1)
        continue
      if not any(q in line for q in QUIET):
        sys.stdout.write("\r  " + line.rstrip() + "\r\n")
        sys.stdout.flush()


def main():
  if not os.path.exists(CMDS):
    sys.exit("cmds.txt not found: start the controller first (bash start_show.sh)")
  print(__doc__.split("\n\n")[1])
  threading.Thread(target=follow_log, daemon=True).start()
  fd = sys.stdin.fileno()
  old = termios.tcgetattr(fd)
  try:
    tty.setcbreak(fd)
    while True:
      ch = sys.stdin.read(1)
      if ch in ("q", "Q", "\x03"):
        break
      cmd = KEYS.get(ch)
      if cmd is None:
        continue
      with open(CMDS, "a") as f:
        f.write(cmd + "\n")
      label = {"x": "DAMPING", "g": "get up / engage", "5": "BACKFLIP", "s": "stop dance"}.get(cmd, f"dance {cmd}")
      sys.stdout.write(f"\r> {label}\r\n")
      sys.stdout.flush()
  finally:
    termios.tcsetattr(fd, termios.TCSADRAIN, old)
    print("keypad closed (controller still running; stop it with: bash stop_show.sh)")


if __name__ == "__main__":
  main()
