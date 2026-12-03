"""Registers the task with gym. Loaded by Isaac Lab through the ``isaaclab.tasks`` entry point."""

import gymnasium as gym

gym.register(
    id="Drone-Follow-Person-v0",
    entry_point="isaaclab.envs:ManagerBasedRLEnv",
    disable_env_checker=True,
    kwargs={
        "env_cfg_entry_point": "drone_follow.env_cfg:DroneFollowPersonEnvCfg",
        "rsl_rl_cfg_entry_point": "drone_follow.agents:DroneFollowPersonPPORunnerCfg",
    },
)
