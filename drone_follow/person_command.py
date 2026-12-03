"""A simulated person that walks around each environment, and the point the drone should hold.

The person is not a physics body: it is a point on the ground (z = 0) that walks with a random
speed and turn rate, re-rolled every few seconds, and turns back toward the centre when it nears
the edge of the arena. The command handed to the policy is the *follow point*: a spot
``follow_distance`` behind the person and ``follow_height`` above the ground.

Command layout, shape (num_envs, 9), all in env-local coordinates (world minus env origin):
    [0:3] follow point   [3:6] person velocity   [6:9] person position
"""

from __future__ import annotations

import math
from collections.abc import Sequence
from dataclasses import MISSING

import torch

import isaaclab.sim as sim_utils
from isaaclab.managers import CommandTerm, CommandTermCfg
from isaaclab.markers import VisualizationMarkers, VisualizationMarkersCfg
from isaaclab.utils import configclass


class PersonFollowCommand(CommandTerm):
    cfg: PersonFollowCommandCfg

    def __init__(self, cfg: PersonFollowCommandCfg, env):
        super().__init__(cfg, env)
        self.robot = env.scene[cfg.asset_name]
        n, dev = self.num_envs, self.device
        self.person_pos = torch.zeros(n, 3, device=dev)
        self.person_vel = torch.zeros(n, 3, device=dev)
        self.heading = torch.zeros(n, device=dev)
        self.speed = torch.zeros(n, device=dev)
        self.turn_rate = torch.zeros(n, device=dev)
        self.follow_point = torch.zeros(n, 3, device=dev)
        self.follow_point[:, 2] = cfg.follow_height
        self._command = torch.zeros(n, 9, device=dev)
        self.metrics["follow_error"] = torch.zeros(n, device=dev)

    def __str__(self) -> str:
        return f"PersonFollowCommand: follow {self.cfg.follow_distance} m behind, {self.cfg.follow_height} m up"

    @property
    def command(self) -> torch.Tensor:
        return self._command

    def _resample_command(self, env_ids: Sequence[int]):
        if isinstance(env_ids, slice):
            env_ids = torch.arange(self.num_envs, device=self.device)[env_ids]
        env_ids = torch.as_tensor(env_ids, device=self.device, dtype=torch.long)
        if env_ids.numel() == 0:
            return
        k = env_ids.numel()
        # fresh episode (counter is incremented after this call): put the person near the centre
        new = env_ids[self.command_counter[env_ids] == 0]
        if new.numel() > 0:
            m = new.numel()
            r = self.cfg.spawn_radius * torch.sqrt(torch.rand(m, device=self.device))
            a = 2 * math.pi * torch.rand(m, device=self.device)
            self.person_pos[new, 0] = r * torch.cos(a)
            self.person_pos[new, 1] = r * torch.sin(a)
            self.person_pos[new, 2] = 0.0
            self.heading[new] = 2 * math.pi * torch.rand(m, device=self.device) - math.pi
        # new walking behaviour for this stretch; some stretches the person just stands still
        speed = torch.empty(k, device=self.device).uniform_(*self.cfg.speed_range)
        stand = torch.rand(k, device=self.device) < self.cfg.stand_probability
        self.speed[env_ids] = torch.where(stand, torch.zeros_like(speed), speed)
        self.turn_rate[env_ids] = torch.empty(k, device=self.device).uniform_(*self.cfg.turn_rate_range)
        self._refresh(env_ids)

    def _update_command(self):
        dt = self._env.step_dt
        # steer back toward the centre when near the arena edge
        dist = torch.linalg.norm(self.person_pos[:, :2], dim=-1)
        to_centre = torch.atan2(-self.person_pos[:, 1], -self.person_pos[:, 0])
        err = torch.atan2(torch.sin(to_centre - self.heading), torch.cos(to_centre - self.heading))
        edge = dist > self.cfg.arena_radius
        turn = torch.where(edge, torch.clamp(2.0 * err, -1.5, 1.5), self.turn_rate)
        self.heading = self.heading + turn * dt
        self.person_vel[:, 0] = self.speed * torch.cos(self.heading)
        self.person_vel[:, 1] = self.speed * torch.sin(self.heading)
        self.person_pos[:, :2] += self.person_vel[:, :2] * dt
        self._refresh(slice(None))

    def _refresh(self, ids):
        h = self.heading[ids]
        self.follow_point[ids, 0] = self.person_pos[ids, 0] - self.cfg.follow_distance * torch.cos(h)
        self.follow_point[ids, 1] = self.person_pos[ids, 1] - self.cfg.follow_distance * torch.sin(h)
        self.follow_point[ids, 2] = self.cfg.follow_height
        self._command[ids, 0:3] = self.follow_point[ids]
        self._command[ids, 3:6] = self.person_vel[ids]
        self._command[ids, 6:9] = self.person_pos[ids]

    def _update_metrics(self):
        drone = self.robot.data.root_pos_w.torch - self._env.scene.env_origins
        self.metrics["follow_error"] = torch.linalg.norm(self.follow_point - drone, dim=-1)

    def _set_debug_vis_impl(self, debug_vis: bool):
        if debug_vis:
            if not hasattr(self, "person_visualizer"):
                self.person_visualizer = VisualizationMarkers(self.cfg.person_visualizer_cfg)
                self.follow_visualizer = VisualizationMarkers(self.cfg.follow_visualizer_cfg)
            self.person_visualizer.set_visibility(True)
            self.follow_visualizer.set_visibility(True)
        elif hasattr(self, "person_visualizer"):
            self.person_visualizer.set_visibility(False)
            self.follow_visualizer.set_visibility(False)

    def _debug_vis_callback(self, event):
        origins = self._env.scene.env_origins
        body = self.person_pos + origins
        body[:, 2] = 0.85  # capsule centre for a 1.7 m tall person
        self.person_visualizer.visualize(body)
        self.follow_visualizer.visualize(self.follow_point + origins)


@configclass
class PersonFollowCommandCfg(CommandTermCfg):
    class_type: type = PersonFollowCommand

    asset_name: str = MISSING
    follow_distance: float = 1.5
    """How far behind the person the drone should be (m)."""
    follow_height: float = 2.0
    """Height above the ground the drone should hold (m)."""
    speed_range: tuple[float, float] = (0.3, 1.6)
    """Walking speed range (m/s). 1.4 m/s is a normal walk."""
    stand_probability: float = 0.2
    turn_rate_range: tuple[float, float] = (-0.6, 0.6)
    """Turn rate range (rad/s)."""
    spawn_radius: float = 1.0
    arena_radius: float = 5.0

    person_visualizer_cfg: VisualizationMarkersCfg = VisualizationMarkersCfg(
        prim_path="/Visuals/Command/person",
        markers={
            "person": sim_utils.CapsuleCfg(
                radius=0.25,
                height=1.2,
                visual_material=sim_utils.PreviewSurfaceCfg(diffuse_color=(1.0, 0.45, 0.1)),
            )
        },
    )
    follow_visualizer_cfg: VisualizationMarkersCfg = VisualizationMarkersCfg(
        prim_path="/Visuals/Command/follow_point",
        markers={
            "follow": sim_utils.SphereCfg(
                radius=0.08,
                visual_material=sim_utils.PreviewSurfaceCfg(diffuse_color=(0.1, 1.0, 0.2)),
            )
        },
    )
