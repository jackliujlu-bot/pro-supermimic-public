import rpolab.getup as g
from mjlab.tasks.registry import load_env_cfg, list_tasks
print([t for t in list_tasks() if t.startswith("RPO")])
c=load_env_cfg("RPO-Settle"); print("settle rewards", list(c.rewards))
from mjlab.entity import Entity
e=Entity(g.dc_motor_robot_cfg()); m=e.spec.compile(); print("dc nu", m.nu)
from rpolab import getup_mdp as gm
print(gm.standing_heights()); print(gm._motor_limits()[2])
