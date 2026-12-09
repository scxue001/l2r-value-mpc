"""The shared cabinet and drawer (assets/drawer.xml) used by tasks B and C."""

from pathlib import Path

import mujoco
import numpy as np

DRAWER = Path(__file__).resolve().parents[1] / "assets" / "drawer.xml"


def test_drawer_names_and_travel():
    m = mujoco.MjModel.from_xml_path(str(DRAWER))
    for obj, name in [(mujoco.mjtObj.mjOBJ_BODY, "cabinet"), (mujoco.mjtObj.mjOBJ_BODY, "drawer"),
                      (mujoco.mjtObj.mjOBJ_JOINT, "drawer_slide"), (mujoco.mjtObj.mjOBJ_GEOM, "handle"),
                      (mujoco.mjtObj.mjOBJ_SITE, "handle"), (mujoco.mjtObj.mjOBJ_SITE, "drawer_slot")]:
        assert mujoco.mj_name2id(m, obj, name) >= 0, name
    j = m.joint("drawer_slide")
    np.testing.assert_allclose(m.jnt_range[j.id], [0.0, 0.22])

    # opening the drawer moves the handle towards the robot (-x) by the same amount
    d = mujoco.MjData(m)
    mujoco.mj_forward(m, d)
    h0 = d.site("handle").xpos.copy()
    d.qpos[m.jnt_qposadr[j.id]] = 0.22
    mujoco.mj_forward(m, d)
    np.testing.assert_allclose(d.site("handle").xpos - h0, [-0.22, 0.0, 0.0], atol=1e-9)
