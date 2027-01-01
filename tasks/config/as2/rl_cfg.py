"""RL configuration for Unitree AS2 velocity task."""

from mjlab.rl import (
  RslRlModelCfg,
  RslRlOnPolicyRunnerCfg,
  RslRlPpoAlgorithmCfg,
)


def unitree_as2_ppo_runner_cfg() -> RslRlOnPolicyRunnerCfg:
  """Create RL runner configuration for Unitree AS2 velocity task."""
  return RslRlOnPolicyRunnerCfg(
    actor=RslRlModelCfg(
      hidden_dims=(512, 256, 128),
      activation="elu",
      obs_normalization=True,
      distribution_cfg={
        "class_name": "GaussianDistribution",
        "init_std": 1.0,
        "std_type": "scalar",
      },
    ),
    critic=RslRlModelCfg(
      hidden_dims=(512, 256, 128),
      activation="elu",
      obs_normalization=True,
    ),
    algorithm=RslRlPpoAlgorithmCfg(
      value_loss_coef=1.0,
      use_clipped_value_loss=True,
      clip_param=0.2,
      entropy_coef=0.01,
      num_learning_epochs=5,
      num_mini_batches=4,
      learning_rate=1.0e-3,
      schedule="adaptive",
      gamma=0.99,
      lam=0.95,
      desired_kl=0.01,
      max_grad_norm=1.0,
    ),
    experiment_name="as2_velocity",
    logger="tensorboard",
    save_interval=100,
    num_steps_per_env=24,
    max_iterations=10001,
  )


def unitree_as2_biped_ppo_runner_cfg() -> RslRlOnPolicyRunnerCfg:
  """Create RL runner configuration for Unitree AS2 bipedal rear-up task."""
  cfg = unitree_as2_ppo_runner_cfg()
  cfg.experiment_name = "as2_biped"
  cfg.save_interval = 250
  cfg.max_iterations = 2500
  return cfg


def unitree_as2_rough_fast_ppo_runner_cfg() -> RslRlOnPolicyRunnerCfg:
  """Create RL runner configuration for Unitree AS2 high-speed rough sprint task."""
  cfg = unitree_as2_ppo_runner_cfg()
  cfg.experiment_name = "as2_rough_fast"
  cfg.save_interval = 250
  cfg.max_iterations = 2000
  return cfg


def unitree_as2_trunk_jump_ppo_runner_cfg() -> RslRlOnPolicyRunnerCfg:
  """Create RL runner configuration for Unitree AS2 Kia e-Niro trunk-jump task."""
  cfg = unitree_as2_ppo_runner_cfg()
  cfg.experiment_name = "as2_trunk_jump"
  cfg.actor.distribution_cfg = {
    "class_name": "GaussianDistribution",
    "init_std": 0.75,
    "std_type": "scalar",
  }
  # Lower entropy coef prevents action-std explosion under action_scale=0.50 while
  # preserving clean exploration up the 0.28 -> 0.78 m sill curriculum.
  cfg.algorithm.entropy_coef = 0.002
  cfg.save_interval = 250
  cfg.max_iterations = 2500
  return cfg


def unitree_as2_handstand_ppo_runner_cfg() -> RslRlOnPolicyRunnerCfg:
  """Create RL runner configuration for Unitree AS2 front-leg handstand task."""
  cfg = unitree_as2_ppo_runner_cfg()
  cfg.experiment_name = "as2_handstand"
  cfg.actor.distribution_cfg = {
    "class_name": "GaussianDistribution",
    "init_std": 0.75,
    "std_type": "scalar",
  }
  cfg.algorithm.entropy_coef = 0.004
  cfg.save_interval = 250
  cfg.max_iterations = 1800
  return cfg


def unitree_as2_sit_wave_ppo_runner_cfg() -> RslRlOnPolicyRunnerCfg:
  """Create RL runner configuration for Unitree AS2 sit-and-wave task."""
  cfg = unitree_as2_ppo_runner_cfg()
  cfg.experiment_name = "as2_sit_wave"
  cfg.actor.distribution_cfg = {
    "class_name": "GaussianDistribution",
    "init_std": 0.75,
    "std_type": "scalar",
  }
  cfg.algorithm.entropy_coef = 0.003
  cfg.save_interval = 250
  cfg.max_iterations = 1500
  return cfg


def unitree_as2_backflip_ppo_runner_cfg() -> RslRlOnPolicyRunnerCfg:
  """Create RL runner configuration for Unitree AS2 360-deg backflip task."""
  cfg = unitree_as2_ppo_runner_cfg()
  cfg.experiment_name = "as2_backflip"
  cfg.actor.distribution_cfg = {
    "class_name": "GaussianDistribution",
    "init_std": 0.85,
    "std_type": "scalar",
  }
  cfg.algorithm.entropy_coef = 0.0025
  cfg.save_interval = 250
  cfg.max_iterations = 2600
  return cfg


def unitree_as2_lie_down_ppo_runner_cfg() -> RslRlOnPolicyRunnerCfg:
  """Create RL runner configuration for Unitree AS2 lie-down / transport crouch task."""
  cfg = unitree_as2_ppo_runner_cfg()
  cfg.experiment_name = "as2_lie_down"
  cfg.actor.distribution_cfg = {
    "class_name": "GaussianDistribution",
    "init_std": 0.65,
    "std_type": "scalar",
  }
  cfg.algorithm.entropy_coef = 0.002
  cfg.save_interval = 200
  cfg.max_iterations = 800
  return cfg


def unitree_as2_trunk_exit_ppo_runner_cfg() -> RslRlOnPolicyRunnerCfg:
  """Create RL runner configuration for Unitree AS2 Kia e-Niro trunk-exit task."""
  cfg = unitree_as2_ppo_runner_cfg()
  cfg.experiment_name = "as2_trunk_exit"
  cfg.actor.distribution_cfg = {
    "class_name": "GaussianDistribution",
    "init_std": 0.75,
    "std_type": "scalar",
  }
  cfg.algorithm.entropy_coef = 0.002
  cfg.save_interval = 250
  cfg.max_iterations = 1800
  return cfg


def unitree_as2_trunk_jump_courtyard_ppo_runner_cfg() -> RslRlOnPolicyRunnerCfg:
  """Create RL runner configuration for warm-start courtyard-slope trunk-jump v3."""
  cfg = unitree_as2_trunk_jump_ppo_runner_cfg()
  cfg.experiment_name = "as2_trunk_jump_courtyard"
  cfg.algorithm.learning_rate = 5.0e-4
  cfg.algorithm.entropy_coef = 0.0015
  cfg.save_interval = 200
  cfg.max_iterations = 800
  return cfg


def unitree_as2_recovery_ppo_runner_cfg() -> RslRlOnPolicyRunnerCfg:
  """Create RL runner configuration for Unitree AS2 47D self-righting recovery task."""
  cfg = unitree_as2_ppo_runner_cfg()
  cfg.experiment_name = "as2_recovery"
  cfg.actor.distribution_cfg = {
    "class_name": "GaussianDistribution",
    "init_std": 0.85,
    "std_type": "scalar",
  }
  cfg.algorithm.entropy_coef = 0.004
  cfg.save_interval = 250
  cfg.max_iterations = 1500
  return cfg


def unitree_as2_climb_ppo_runner_cfg() -> RslRlOnPolicyRunnerCfg:
  """Create RL runner configuration for Unitree AS2 234D stair & steep-slope climb task."""
  cfg = unitree_as2_ppo_runner_cfg()
  cfg.experiment_name = "as2_climb"
  cfg.actor.distribution_cfg = {
    "class_name": "GaussianDistribution",
    "init_std": 0.75,
    "std_type": "scalar",
  }
  cfg.algorithm.entropy_coef = 0.004
  cfg.save_interval = 250
  cfg.max_iterations = 1400
  return cfg


def unitree_as2_climb_v2_ppo_runner_cfg() -> RslRlOnPolicyRunnerCfg:
  """Create RL runner configuration for smooth bidirectional Unitree AS2 234D Climb v2."""
  cfg = unitree_as2_ppo_runner_cfg()
  cfg.experiment_name = "as2_climb_v2"
  cfg.actor.distribution_cfg = {
    "class_name": "GaussianDistribution",
    "init_std": 0.55,
    "std_type": "scalar",
  }
  cfg.algorithm.learning_rate = 6.0e-4
  cfg.algorithm.entropy_coef = 0.0025
  cfg.save_interval = 200
  cfg.max_iterations = 800
  return cfg


def unitree_as2_rough_v3_ppo_runner_cfg() -> RslRlOnPolicyRunnerCfg:
  """Create RL runner configuration for Unitree AS2 Rough V3 sprint + braking task."""
  cfg = unitree_as2_ppo_runner_cfg()
  cfg.experiment_name = "as2_rough_v3"
  cfg.actor.distribution_cfg = {
    "class_name": "GaussianDistribution",
    "init_std": 0.45,
    "std_type": "scalar",
  }
  cfg.algorithm.learning_rate = 5.0e-4
  cfg.algorithm.entropy_coef = 0.002
  cfg.save_interval = 250
  cfg.max_iterations = 1000
  return cfg
