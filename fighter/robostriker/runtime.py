"""Shared construction of the pinned environment and released controller."""


def make_environment(num_envs, seed, video=False, training=False, filtered_reward=False, balance_weight=None):
    import isaaclab.sim as sim_utils
    from environment import CompatibleCombatEnv
    from physics_errors import PhysicsErrorGuard
    from whole_body_tracking.tasks.combat.config.g1_vs_g1.g1_vs_g1_env_cfg import G1vsG1EnvCfg_SMPLREW
    from rsl_rl.env import RslVecMAEnvWrapper

    cfg = G1vsG1EnvCfg_SMPLREW()
    cfg.seed = seed
    cfg.scene.num_envs = num_envs
    cfg.sim.device = "cuda:0"
    # The default 163,840 patches overflows while spawning 6,144 boxing
    # environments. Reserve headroom per robot pair; this changes capacity,
    # not geometry, solver settings or contact forces.
    cfg.sim.physx.gpu_max_rigid_patch_count = max(cfg.sim.physx.gpu_max_rigid_patch_count, 64 * num_envs)
    if training:
        from reward_state import isolated_punch_reward
        for reward_cfg in cfg.rewards.values():
            reward_cfg.complete_punch_reward.func = isolated_punch_reward
            if balance_weight is not None:
                reward_cfg.balance.weight = balance_weight
            if filtered_reward:
                # The learner adds one event per measured strike instead of
                # correlating unrelated net forces on fists and torso.
                reward_cfg.offensive_hit_reward_punch.weight = 0.0
                reward_cfg.defensive_hit_penalty_punch.weight = 0.0
                reward_cfg.terminate_reward.weight = 0.0
    cfg.scene.terrain.visual_material = sim_utils.PreviewSurfaceCfg(diffuse_color=(0.12, 0.14, 0.17))
    cfg.scene.sky_light.spawn.texture_file = None
    cfg.viewer.eye = (4.0, -4.0, 2.8)
    cfg.viewer.lookat = (0.0, 0.0, 0.9)
    cfg.viewer.resolution = (1280, 720)
    for name in ("contact_sensor_robot_A", "contact_sensor_robot_B", "contact_sensor_robot_A_torso", "contact_sensor_robot_B_torso"):
        getattr(cfg.scene, name).debug_vis = False
    guard = PhysicsErrorGuard()
    base = CompatibleCombatEnv(cfg, render_mode="rgb_array" if video else None)
    guard.check()
    base.physics_error_guard = guard
    return RslVecMAEnvWrapper(base)


def make_runner(env, checkpoint):
    from whole_body_tracking.tasks.combat.config.g1_vs_g1.agents.rsl_rl_ppo_cfg import G1FlatPPORunnerStage3Cfg
    from rsl_rl.runners.on_policy_runner_stage3 import OnPolicyRunnerStage3

    agent_cfg = G1FlatPPORunnerStage3Cfg().to_dict()
    agent_cfg["algorithm"]["amp_cfg"] = None
    runner = OnPolicyRunnerStage3(env, agent_cfg, device=env.device, is_train=False)
    runner.load(str(checkpoint), load_optimizer=False)
    runner.eval_mode()
    return runner
