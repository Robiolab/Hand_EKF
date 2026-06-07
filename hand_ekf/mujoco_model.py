"""MuJoCo model of the 2-DOF finger.

The MJCF XML is parameterised by :class:`~hand_ekf.config.FingerGeometry` so the
geometry can be changed in one place. Two hinge joints (``joint_1``/``joint_2``)
move in the Y-Z plane; accelerometer and gyro sites sit at each link's centre of
mass (``i1``/``i2``) and a ``framepos`` site (``punto_c``) tracks the fingertip.
"""

from __future__ import annotations

import mujoco

from .config import DEFAULT_CONFIG, FingerGeometry

# MJCF template. ``{...}`` placeholders are filled from FingerGeometry.as_mjcf_params().
MJCF_TEMPLATE = """
<mujoco model="brazo_robotico_3_segmentos">
  <option timestep="0.002" gravity="0 0 -9.81"/>

  <visual>
    <headlight diffuse="0.6 0.6 0.6" ambient="0.3 0.3 0.3" specular="0 0 0"/>
    <rgba haze="0.15 0.25 0.35 1"/>
    <global azimuth="0" elevation="-20"/>
  </visual>

  <asset>
    <texture type="skybox" builtin="gradient" rgb1="0.3 0.5 0.7" rgb2="0 0 0" width="512" height="3072"/>
    <texture type="2d" name="groundplane" builtin="checker" mark="edge" rgb1="0.2 0.3 0.4" rgb2="0.1 0.2 0.3" markrgb="0.8 0.8 0.8" width="300" height="300"/>
    <material name="groundplane" texture="groundplane" texuniform="true" texrepeat="5 5" reflectance="0.2"/>
  </asset>

  <worldbody>
    <geom name="floor" size="0 0 0.05" type="plane" material="groundplane"/>
    <light pos="0 0 3" dir="0 0 -1" directional="true"/>

    <camera name="vista_plana" pos="0.2 0 0.045" euler="90 90 0"/>

    <body name="seg0_base" pos="0 0 0">
      <geom type="capsule" fromto="0 0 0 0 0 {l0}" size="{w0}" rgba="0.5 0.5 0.5 1" />

      <body name="seg1" pos="0 0 {l0}">
        <joint name="joint_1" type="hinge" axis="1 0 0" range="-90 90" damping="{b}" stiffness="0"/>
        <geom type="capsule" fromto="0 0 0 0 0 {l1}" size="{w1}" rgba="0.2 0.2 0.8 1" />
        <site name="i1" pos="0 0 {i1}"/>
        <site name="punta_seg1" pos="0 0 {l1}"/>

        <body name="seg2" pos="0 0 {l1}">
          <joint name="joint_2" type="hinge" axis="1 0 0" range="-120 120" damping="{b}"/>
          <geom type="capsule" fromto="0 0 0 0 0 {l2}" size="{w2}" rgba="0.8 0.2 0.2 1" />
          <site name="i2" pos="0 0 {i2}"/>
          <site name="punto_c" pos="0 0 {l2}"/>
        </body>
      </body>
    </body>

  </worldbody>

  <actuator>
    <general joint="joint_1" />
    <general joint="joint_2" />
  </actuator>

  <sensor>
    <framepos name="pos_punta_seg1" objtype="site" objname="punta_seg1"/>
    <accelerometer name="acc_i1" site="i1"/>
    <gyro name="gyro1" site="i1"/>

    <framepos name="pos_c" objtype="site" objname="punto_c"/>
    <accelerometer name="acc_i2" site="i2"/>
    <gyro name="gyro2" site="i2"/>
  </sensor>

</mujoco>
"""


def build_mjcf(geometry: FingerGeometry = DEFAULT_CONFIG.geometry) -> str:
    """Return the MJCF XML string for the given geometry."""
    return MJCF_TEMPLATE.format(**geometry.as_mjcf_params())


def build_model(geometry: FingerGeometry = DEFAULT_CONFIG.geometry) -> mujoco.MjModel:
    """Compile and return a :class:`mujoco.MjModel` for the finger."""
    return mujoco.MjModel.from_xml_string(build_mjcf(geometry))


def print_link_properties(model: mujoco.MjModel, geometry: FingerGeometry) -> None:
    """Print mass/inertia of each moving link (handy sanity check)."""
    seg1_id = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, "seg1")
    seg2_id = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, "seg2")

    mass_seg1 = model.body_mass[seg1_id]
    inertia_seg1 = model.body_inertia[seg1_id]
    mass_seg2 = model.body_mass[seg2_id]
    inertia_seg2 = model.body_inertia[seg2_id]

    print("Propiedades de cada cuerpo:")
    print("Segmento 1")
    print(f"  Longitud: {geometry.l1 * 100} cm, masa: {mass_seg1 * 1000:.4f} g, "
          f"inercia: {inertia_seg1[0]:.3e} kg m^2")
    print("-" * 60)
    print("Segmento 2")
    print(f"  Longitud: {geometry.l2 * 100} cm, masa: {mass_seg2 * 1000:.4f} g, "
          f"inercia: {inertia_seg2[0]:.3e} kg m^2")
