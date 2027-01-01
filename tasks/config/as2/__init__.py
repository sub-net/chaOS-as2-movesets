from mjlab.tasks.registry import register_mjlab_task
from src.tasks.velocity.rl import VelocityOnPolicyRunner

from .env_cfgs import (
  unitree_as2_backflip_env_cfg,
  unitree_as2_biped_env_cfg,
  unitree_as2_climb_env_cfg,
  unitree_as2_climb_v2_env_cfg,
  unitree_as2_flat_env_cfg,
  unitree_as2_handstand_env_cfg,
  unitree_as2_lie_down_env_cfg,
  unitree_as2_recovery_env_cfg,
  unitree_as2_rough_env_cfg,
  unitree_as2_rough_fast_env_cfg,
  unitree_as2_rough_v3_env_cfg,
  unitree_as2_sit_wave_env_cfg,
  unitree_as2_trunk_exit_env_cfg,
  unitree_as2_trunk_jump_courtyard_env_cfg,
  unitree_as2_trunk_jump_env_cfg,
)
from .rl_cfg import (
  unitree_as2_backflip_ppo_runner_cfg,
  unitree_as2_biped_ppo_runner_cfg,
  unitree_as2_climb_ppo_runner_cfg,
  unitree_as2_climb_v2_ppo_runner_cfg,
  unitree_as2_handstand_ppo_runner_cfg,
  unitree_as2_lie_down_ppo_runner_cfg,
  unitree_as2_ppo_runner_cfg,
  unitree_as2_recovery_ppo_runner_cfg,
  unitree_as2_rough_fast_ppo_runner_cfg,
  unitree_as2_rough_v3_ppo_runner_cfg,
  unitree_as2_sit_wave_ppo_runner_cfg,
  unitree_as2_trunk_exit_ppo_runner_cfg,
  unitree_as2_trunk_jump_courtyard_ppo_runner_cfg,
  unitree_as2_trunk_jump_ppo_runner_cfg,
)

register_mjlab_task(
  task_id="Unitree-AS2-Rough",
  env_cfg=unitree_as2_rough_env_cfg(),
  play_env_cfg=unitree_as2_rough_env_cfg(play=True),
  rl_cfg=unitree_as2_ppo_runner_cfg(),
  runner_cls=VelocityOnPolicyRunner,
)

register_mjlab_task(
  task_id="Unitree-AS2-Rough-Fast",
  env_cfg=unitree_as2_rough_fast_env_cfg(),
  play_env_cfg=unitree_as2_rough_fast_env_cfg(play=True),
  rl_cfg=unitree_as2_rough_fast_ppo_runner_cfg(),
  runner_cls=VelocityOnPolicyRunner,
)

register_mjlab_task(
  task_id="Unitree-AS2-Trunk-Jump",
  env_cfg=unitree_as2_trunk_jump_env_cfg(),
  play_env_cfg=unitree_as2_trunk_jump_env_cfg(play=True),
  rl_cfg=unitree_as2_trunk_jump_ppo_runner_cfg(),
  runner_cls=VelocityOnPolicyRunner,
)

register_mjlab_task(
  task_id="Unitree-AS2-Flat",
  env_cfg=unitree_as2_flat_env_cfg(),
  play_env_cfg=unitree_as2_flat_env_cfg(play=True),
  rl_cfg=unitree_as2_ppo_runner_cfg(),
  runner_cls=VelocityOnPolicyRunner,
)

register_mjlab_task(
  task_id="Unitree-AS2-Biped",
  env_cfg=unitree_as2_biped_env_cfg(),
  play_env_cfg=unitree_as2_biped_env_cfg(play=True),
  rl_cfg=unitree_as2_biped_ppo_runner_cfg(),
  runner_cls=VelocityOnPolicyRunner,
)

register_mjlab_task(
  task_id="Unitree-AS2-Handstand",
  env_cfg=unitree_as2_handstand_env_cfg(),
  play_env_cfg=unitree_as2_handstand_env_cfg(play=True),
  rl_cfg=unitree_as2_handstand_ppo_runner_cfg(),
  runner_cls=VelocityOnPolicyRunner,
)

register_mjlab_task(
  task_id="Unitree-AS2-Sit-Wave",
  env_cfg=unitree_as2_sit_wave_env_cfg(),
  play_env_cfg=unitree_as2_sit_wave_env_cfg(play=True),
  rl_cfg=unitree_as2_sit_wave_ppo_runner_cfg(),
  runner_cls=VelocityOnPolicyRunner,
)

register_mjlab_task(
  task_id="Unitree-AS2-Backflip",
  env_cfg=unitree_as2_backflip_env_cfg(),
  play_env_cfg=unitree_as2_backflip_env_cfg(play=True),
  rl_cfg=unitree_as2_backflip_ppo_runner_cfg(),
  runner_cls=VelocityOnPolicyRunner,
)

register_mjlab_task(
  task_id="Unitree-AS2-Lie-Down",
  env_cfg=unitree_as2_lie_down_env_cfg(),
  play_env_cfg=unitree_as2_lie_down_env_cfg(play=True),
  rl_cfg=unitree_as2_lie_down_ppo_runner_cfg(),
  runner_cls=VelocityOnPolicyRunner,
)

register_mjlab_task(
  task_id="Unitree-AS2-Trunk-Exit",
  env_cfg=unitree_as2_trunk_exit_env_cfg(),
  play_env_cfg=unitree_as2_trunk_exit_env_cfg(play=True),
  rl_cfg=unitree_as2_trunk_exit_ppo_runner_cfg(),
  runner_cls=VelocityOnPolicyRunner,
)

register_mjlab_task(
  task_id="Unitree-AS2-Trunk-Jump-Courtyard",
  env_cfg=unitree_as2_trunk_jump_courtyard_env_cfg(),
  play_env_cfg=unitree_as2_trunk_jump_courtyard_env_cfg(play=True),
  rl_cfg=unitree_as2_trunk_jump_courtyard_ppo_runner_cfg(),
  runner_cls=VelocityOnPolicyRunner,
)

register_mjlab_task(
  task_id="Unitree-AS2-Recovery",
  env_cfg=unitree_as2_recovery_env_cfg(),
  play_env_cfg=unitree_as2_recovery_env_cfg(play=True),
  rl_cfg=unitree_as2_recovery_ppo_runner_cfg(),
  runner_cls=VelocityOnPolicyRunner,
)

register_mjlab_task(
  task_id="Unitree-AS2-Climb",
  env_cfg=unitree_as2_climb_env_cfg(),
  play_env_cfg=unitree_as2_climb_env_cfg(play=True),
  rl_cfg=unitree_as2_climb_ppo_runner_cfg(),
  runner_cls=VelocityOnPolicyRunner,
)

register_mjlab_task(
  task_id="Unitree-AS2-Climb-V2",
  env_cfg=unitree_as2_climb_v2_env_cfg(),
  play_env_cfg=unitree_as2_climb_v2_env_cfg(play=True),
  rl_cfg=unitree_as2_climb_v2_ppo_runner_cfg(),
  runner_cls=VelocityOnPolicyRunner,
)

register_mjlab_task(
  task_id="Unitree-AS2-Rough-V3",
  env_cfg=unitree_as2_rough_v3_env_cfg(),
  play_env_cfg=unitree_as2_rough_v3_env_cfg(play=True),
  rl_cfg=unitree_as2_rough_v3_ppo_runner_cfg(),
  runner_cls=VelocityOnPolicyRunner,
)

from .lab_acrobatics_cfgs import register_lab_acrobatics_tasks
from .lab_posture_cfgs import register_lab_posture_tasks

register_lab_posture_tasks()
register_lab_acrobatics_tasks()
from .trunk_reverse_cfgs import register_trunk_reverse_tasks

register_trunk_reverse_tasks()
from .beam_balance_cfgs import register_beam_balance_tasks

register_beam_balance_tasks()
