"""Pure model-space comparison in the policy interpreter. No changes to the live simulation."""
import mujoco
import numpy as np
from robot_io import _numbers


def landmarks(env, joints):
    data = mujoco.MjData(env.model)
    data.qpos[env.joint_qpos_addresses] = _numbers(joints, 6, "Measured joints")
    mujoco.mj_forward(env.model, data)
    sites = {"grasp": env.grasp_site_id, "moving": env.moving_pad_site_id,
             "fixed": env.fixed_pad_site_id}
    points = {name: 1000*(env.base_rotation.T @ (data.site_xpos[i]-env.base_origin))
              for name, i in sites.items()}
    points["midpoint"] = (points["moving"]+points["fixed"])/2
    return {name: p.round(5).tolist() for name,p in points.items()}
