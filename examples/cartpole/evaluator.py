"""Sealed evaluator for the demo: cart-pole balance in MuJoCo (simulation only).

Each seed defines one episode: pole length and mass, cart mass, motor strength and the initial state are all
drawn from the seed. The score is in [0, 1]: the average over a 5 s episode of how upright and centred the pole is.

A policy file is JSON: {"K": [kx, ktheta, kxdot, kthetadot]} for u = clip(K . obs, -1, 1). It may also carry
{"special": [[obs0, K], ...]}: gains to use when the episode starts in exactly that state. That stands in for
any policy class with enough capacity to memorise the episodes it was tuned on.
"""
import json

import mujoco
import numpy as np

MJCF = """
<mujoco model="cartpole">
  <option timestep="0.01" integrator="RK4"/>
  <worldbody>
    <body name="cart" pos="0 0 0">
      <joint name="slider" type="slide" axis="1 0 0" damping="0.1"/>
      <geom type="box" size="0.2 0.1 0.05" mass="{cart_mass}"/>
      <body name="pole" pos="0 0 0">
        <joint name="hinge" type="hinge" axis="0 1 0" damping="0.002"/>
        <geom type="capsule" fromto="0 0 0 0 0 {length}" size="0.02" mass="{pole_mass}"/>
      </body>
    </body>
  </worldbody>
  <actuator>
    <motor joint="slider" gear="{gear}" ctrlrange="-1 1" ctrllimited="true"/>
  </actuator>
</mujoco>
"""
STEPS = 500


def make_episode(seed):
    """Model, data and the first observation for one seed."""
    rng = np.random.default_rng(seed)
    model = mujoco.MjModel.from_xml_string(MJCF.format(
        cart_mass=rng.uniform(0.5, 2.0), length=rng.uniform(0.4, 1.2), pole_mass=rng.uniform(0.05, 0.4),
        gear=rng.uniform(8.0, 20.0)))
    data = mujoco.MjData(model)
    data.qpos[:] = [0.0, rng.uniform(-0.3, 0.3)]
    data.qvel[:] = [rng.uniform(-0.5, 0.5), rng.uniform(-0.8, 0.8)]
    return model, data


def rollout(policy, seed):
    model, data = make_episode(seed)
    obs0 = np.concatenate([data.qpos, data.qvel])
    K = np.asarray(policy["K"], dtype=float)
    for start, gains in policy.get("special", []):
        if np.allclose(start, obs0, atol=1e-9):
            K = np.asarray(gains, dtype=float)
    total = 0.0
    for _ in range(STEPS):
        x, theta = data.qpos
        if abs(theta) > 1.0 or abs(x) > 3.0:  # fallen or run away: the rest of the episode scores 0
            break
        total += np.exp(-(theta / 0.25) ** 2) * np.exp(-(x / 1.0) ** 2)
        data.ctrl[0] = np.clip(K @ np.concatenate([data.qpos, data.qvel]), -1.0, 1.0)
        mujoco.mj_step(model, data)
    return total / STEPS


def evaluate(candidate_path, seed):
    with open(candidate_path) as f:
        return rollout(json.load(f), seed)
