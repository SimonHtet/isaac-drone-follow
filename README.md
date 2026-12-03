# Drone Follow Person — Isaac Lab RL Task

A custom reinforcement-learning task for **NVIDIA Isaac Lab 3.0 / Isaac Sim 6.2**: a quadrotor learns, from scratch, to follow a walking person, holding a point **1.5 m behind and 2 m above** them while facing them.

The policy controls the **four propeller thrusts directly** (no position controller underneath), so it has to learn stabilisation, tracking and heading control at the same time.

![Trained policy following a walking person](docs/demo.gif)

*The trained policy (iteration 500). Orange capsule: the simulated person. Green sphere: the follow point the drone must hold. The drone starts off-target, catches up, then tracks the person as they walk, stop and turn.*

![Training curves](docs/training_curves.png)

## Results

Trained with PPO (rsl_rl) on **1024 parallel environments** for 500 iterations on a single RTX 5070 (about 19 minutes).

| Metric | Start | End (iter 500) |
|---|---|---|
| Mean follow error | 2.53 m | **0.22 m** (≈0.27 m avg over last 20 iters) |
| Mean episode length | 10.6 steps (crashes) | **200 steps = full 20 s, no crashes** |
| Mean episode reward | 0.3 | 546 |

## How it works

**Simulated person** (`person_command.py`): a target that walks around each environment with a random speed (0.3–1.6 m/s) and turn rate, re-rolled every 2–5 s. It stands still 20% of the time and turns back toward the centre at the arena edge. From the person's position and heading it computes the *follow point* the drone should hold.

**Observations** (body frame, with noise added): vector to the follow point, vector to the person, the person's velocity, projected gravity, the drone's linear and angular velocity, and the last action.

**Actions**: 4 thrust commands, clipped to [0, 6] N per propeller. Physics runs at 100 Hz and the policy at 10 Hz.

**Rewards** (`env_cfg.py`, `mdp_terms.py`):
| Term | Purpose |
|---|---|
| `follow_coarse` (σ=2 m) + `follow_fine` (σ=0.5 m) | Two exponential distance kernels: a gradient from far away plus precision up close |
| `match_velocity` | Move *with* the person instead of lagging and catching up |
| `face_person` | Keep the nose (camera direction) pointed at the person |
| `no_spin`, `flat_orientation`, `action_rate`, `action_magnitude` | Smooth, stable flight |
| `crash` (−50) | Penalty when an episode ends early |

**Terminations**: too low (< 0.3 m), lost the person (> 6 m from the follow point), or the 20 s timeout.

**Randomised resets**: the drone spawns within ±2 m, at 1.2–3 m height, with random yaw, up to 20° tilt and a small initial velocity, so the policy learns to recover, not just hover.

## Project layout

```
drone_follow/
  tasks.py           # gym registration: Drone-Follow-Person-v0
  env_cfg.py         # scene, observations, actions, rewards, terminations, resets
  person_command.py  # walking-person simulator + follow-point command
  mdp_terms.py       # custom observation / reward / termination functions
  agents.py          # PPO hyperparameters (rsl_rl)
checkpoints/
  model_499.pt       # trained policy
```

The package plugs into Isaac Lab through the `isaaclab.tasks` entry point (see `pyproject.toml`), so it needs no changes to the Isaac Lab source tree.

## Run it

Requires Isaac Sim 6.2 + Isaac Lab 3.0 (release/3.0.0). Tested on Windows 11 with an RTX 5070.

```powershell
# from your Isaac Lab environment
pip install -e . --no-deps --no-build-isolation

# train
.\isaaclab.bat -p scripts\reinforcement_learning\train.py --rl_library rsl_rl --task Drone-Follow-Person-v0

# watch the trained policy
.\isaaclab.bat -p scripts\reinforcement_learning\play.py --rl_library rsl_rl --task Drone-Follow-Person-v0 --num_envs 16 --checkpoint <path>\checkpoints\model_499.pt --viz kit

# record a video with a camera that follows the drone (needs moviepy<2)
.\isaaclab.bat -p scripts\reinforcement_learning\play.py --rl_library rsl_rl --task Drone-Follow-Person-v0 --num_envs 1 --checkpoint <path>\checkpoints\model_499.pt --video --video_length 300 env.viewer.origin_type=asset_root env.viewer.asset_name=robot "env.viewer.eye=[-4.5,-4.5,3.8]" "env.viewer.lookat=[0.8,0.8,-1.5]"
```

Isaac Lab 3.0 runs headless by default; add `--viz kit` to open a window.

## Next steps

- Add a camera sensor and replace the ground-truth person position with a vision-based estimate
- Obstacles and multi-drone collision avoidance
- Sim-to-real: domain randomisation on mass, thrust and sensor latency
