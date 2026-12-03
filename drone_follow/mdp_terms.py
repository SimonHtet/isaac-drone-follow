"""Observation, reward and termination terms for following a person.

All of them read the ``person`` command (see person_command.py for its layout).
"""

from __future__ import annotations

import torch

import isaaclab.utils.math as math_utils
from isaaclab.managers import SceneEntityCfg


def _drone_pos(env, asset_cfg):
    return env.scene[asset_cfg.name].data.root_pos_w.torch - env.scene.env_origins


def _to_body(env, asset_cfg, vec_w):
    quat = env.scene[asset_cfg.name].data.root_link_quat_w.torch
    return math_utils.quat_apply_inverse(quat, vec_w)


# ---------------------------------------------------------------- observations


def follow_point_rel_b(env, command_name: str = "person", asset_cfg: SceneEntityCfg = SceneEntityCfg("robot")):
    """Vector from the drone to the follow point, in the drone's body frame (3)."""
    cmd = env.command_manager.get_command(command_name)
    rel = cmd[:, 0:3] - _drone_pos(env, asset_cfg)
    return torch.clamp(_to_body(env, asset_cfg, rel), -5.0, 5.0)


def person_rel_b(env, command_name: str = "person", asset_cfg: SceneEntityCfg = SceneEntityCfg("robot")):
    """Vector from the drone to the person, in the drone's body frame (3)."""
    cmd = env.command_manager.get_command(command_name)
    rel = cmd[:, 6:9] - _drone_pos(env, asset_cfg)
    return torch.clamp(_to_body(env, asset_cfg, rel), -8.0, 8.0)


def person_vel_b(env, command_name: str = "person", asset_cfg: SceneEntityCfg = SceneEntityCfg("robot")):
    """The person's walking velocity, in the drone's body frame (3)."""
    cmd = env.command_manager.get_command(command_name)
    return _to_body(env, asset_cfg, cmd[:, 3:6])


# ---------------------------------------------------------------- rewards


def follow_distance_exp(
    env, std: float, command_name: str = "person", asset_cfg: SceneEntityCfg = SceneEntityCfg("robot")
):
    """1 when the drone sits exactly on the follow point, falling off with distance."""
    cmd = env.command_manager.get_command(command_name)
    err2 = torch.sum(torch.square(cmd[:, 0:3] - _drone_pos(env, asset_cfg)), dim=1)
    return torch.exp(-err2 / std**2)


def match_person_velocity_exp(
    env, std: float, command_name: str = "person", asset_cfg: SceneEntityCfg = SceneEntityCfg("robot")
):
    """1 when the drone moves at the same velocity as the person."""
    cmd = env.command_manager.get_command(command_name)
    vel = env.scene[asset_cfg.name].data.root_lin_vel_w.torch
    err2 = torch.sum(torch.square(vel - cmd[:, 3:6]), dim=1)
    return torch.exp(-err2 / std**2)


def face_person_exp(
    env, std: float, command_name: str = "person", asset_cfg: SceneEntityCfg = SceneEntityCfg("robot")
):
    """1 when the drone's nose (body +x) points at the person, in the horizontal plane."""
    cmd = env.command_manager.get_command(command_name)
    rel = cmd[:, 6:9] - _drone_pos(env, asset_cfg)
    want = torch.atan2(rel[:, 1], rel[:, 0])
    _, _, yaw = math_utils.euler_xyz_from_quat(env.scene[asset_cfg.name].data.root_quat_w.torch)
    err = math_utils.wrap_to_pi(want - yaw)
    return torch.exp(-(err**2) / std**2)


def ang_vel_exp(env, std: float, asset_cfg: SceneEntityCfg = SceneEntityCfg("robot")):
    """1 when the drone is not spinning."""
    w = env.scene[asset_cfg.name].data.root_ang_vel_b.torch
    return torch.exp(-torch.sum(torch.square(w), dim=1) / std**2)


# ---------------------------------------------------------------- terminations


def lost_person(
    env, max_distance: float, command_name: str = "person", asset_cfg: SceneEntityCfg = SceneEntityCfg("robot")
):
    """End the episode if the drone drifts too far from the follow point."""
    cmd = env.command_manager.get_command(command_name)
    return torch.linalg.norm(cmd[:, 0:3] - _drone_pos(env, asset_cfg), dim=1) > max_distance


def too_low(env, min_height: float, asset_cfg: SceneEntityCfg = SceneEntityCfg("robot")):
    """End the episode if the drone is about to hit the ground."""
    return _drone_pos(env, asset_cfg)[:, 2] < min_height
