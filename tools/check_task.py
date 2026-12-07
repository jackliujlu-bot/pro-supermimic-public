import time; t=time.time()
import rpolab.tasks
print("import", time.time()-t, flush=True)
from mjlab.tasks.registry import load_env_cfg
from mjlab.entity import Entity
from rpolab.robot import get_rpo_robot_cfg
e=Entity(get_rpo_robot_cfg()); m=e.spec.compile()
print("nu",m.nu,"nq",m.nq, [m.actuator(i).name for i in range(3)], flush=True)
print("coll geoms", sum(1 for g in range(m.ngeom) if m.geom_contype[g]))
c=load_env_cfg("SuperMimic-GenCoord-RPO"); print("ok", list(c.observations))
