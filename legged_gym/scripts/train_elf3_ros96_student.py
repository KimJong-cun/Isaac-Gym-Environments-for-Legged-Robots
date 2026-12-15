"""在同一个 ELF3 环境中蒸馏走停专家；不改动原 PPO 训练入口。"""

import math
from collections import deque
from datetime import datetime
from pathlib import Path

from isaacgym import gymutil  # Isaac Gym 必须在 torch 之前加载。
import torch
from torch.nn import functional as F

from legged_gym import LEGGED_GYM_ROOT_DIR
from legged_gym.envs import task_registry
from legged_gym.utils import class_to_dict
from rsl_rl.modules import ActorCritic


TASK = 'elf3_stop_ros96'
EXPERT_TASK = 'elf3_stop_gait'
ROOT = Path(LEGGED_GYM_ROOT_DIR)
EXPERT = ROOT / 'logs/stop_elf3_gait/Dec08_12-41-40_/model_8800.pt'
SPEEDS = (0.25, 0.375, 0.50)


def build_teacher_observations(env, expert_cfg):
    """从同一仿真状态重建专家观测，不写入学生的 obs_buf。"""
    scales = expert_cfg.normalization.obs_scales
    command_scale = env.commands.new_tensor((scales.lin_vel, scales.lin_vel, scales.ang_vel))
    angle = env.walk_phase * (2 * math.pi)
    obs = torch.cat((
        env.base_lin_vel * scales.lin_vel,
        env.base_ang_vel * scales.ang_vel,
        env.projected_gravity,
        env.commands[:, :3] * command_scale,
        (env.dof_pos - env.default_dof_pos) * scales.dof_pos,
        env.dof_vel * scales.dof_vel,
        env.actions,
        torch.stack((angle.sin(), angle.cos()), dim=1),
        F.one_hot(env.stop_stage, num_classes=3).to(angle.dtype),
    ), dim=1)
    return obs.clamp(-expert_cfg.normalization.clip_observations,
                     expert_cfg.normalization.clip_observations)


@torch.no_grad()
def evaluate_walk(env, policy, duration=4.0):
    """每档测持续行走；跌倒后的采样窗口按零速度计。"""
    old_range = env.command_ranges['lin_vel_x']
    old_probability = env.cfg.stop.walk_only_probability
    results = []
    steps = round(duration / env.dt)
    warmup = round(2 / env.dt)
    if not warmup < steps < env.max_episode_length:
        raise ValueError('Evaluation must outlast warmup and finish before the episode timeout')
    try:
        env.cfg.stop.walk_only_probability = 1.0
        for speed in SPEEDS:
            env.command_ranges['lin_vel_x'] = [speed, speed]
            obs, _ = env.reset()
            live = torch.ones(env.num_envs, device=env.device, dtype=torch.bool)
            velocity_sum = torch.zeros((), device=env.device)
            for i in range(steps):
                if i >= warmup:
                    velocity_sum += env.base_lin_vel[:, 0].masked_fill(~live, 0).sum()
                obs, _, _, done, _ = env.step(policy(obs))
                live &= ~done
            results.append((velocity_sum.item() / (env.num_envs * (steps - warmup)), live.sum().item()))
    finally:
        env.command_ranges['lin_vel_x'] = old_range
        env.cfg.stop.walk_only_probability = old_probability
    return results


@torch.no_grad()
def evaluate_stop(env, policy):
    """先走约 4 秒再归零，统计 6 秒后仍站稳的环境数。"""
    cfg = env.cfg.stop
    old_settings = cfg.walk_only_probability, cfg.walk_time_range_s, env.command_ranges['lin_vel_x']
    results = []
    try:
        cfg.walk_only_probability = 0.0
        cfg.walk_time_range_s = [4.0, 4.0]
        for speed in SPEEDS:
            env.command_ranges['lin_vel_x'] = [speed, speed]
            obs, _ = env.reset()
            live = torch.ones(env.num_envs, device=env.device, dtype=torch.bool)
            for _ in range(round(10 / env.dt) - 1):
                obs, _, _, done, _ = env.step(policy(obs))
                live &= ~done
            held = live & (env.stop_stage == env.STAND) & (env.stop_stable_steps >= env.stop_hold_steps)
            results.append((held.sum().item(), live.sum().item()))
    finally:
        cfg.walk_only_probability, cfg.walk_time_range_s, env.command_ranges['lin_vel_x'] = old_settings
    return results


def report_stop(label, results, count):
    print(f'{label}: ' + ' | '.join(
        f'{speed:.3f}→0 m/s, stable={held}/{count}, survived={alive}/{count}'
        for speed, (held, alive) in zip(SPEEDS, results)
    ), flush=True)


def sample_rollout(rollout, balance_stages):
    x, y, groups = rollout
    if not balance_stages or len(groups) < 2:
        ids = torch.randint(x.size(0), (2048,), device=x.device)
    else:
        # 按阶段取样，防止短暂减速帧被大量行走或静站帧淹没。
        ids = torch.cat([group[torch.randint(group.numel(), (2048 // len(groups),), device=x.device)]
                         for group in groups])
    return x[ids], y[ids]


def report(label, results, count):
    print(f'{label}: ' + ' | '.join(
        f'{speed:.3f}→{vx:.3f} m/s, survived={alive}/{count}'
        for speed, (vx, alive) in zip(SPEEDS, results)
    ), flush=True)


def save_student(path, student, scale, expert_path, round_id, metrics, stop_metrics=None):
    state = student.state_dict()
    # 将训练用的输入缩放折叠进第一层，推理仍直接接收 ROS2 原始单位。
    state['actor.0.weight'] = state['actor.0.weight'] / scale
    torch.save({
        'model_state_dict': state,
        'expert_checkpoint': str(expert_path),
        'iter': round_id,
        'walk_metrics': metrics,
        'stop_metrics': stop_metrics,
        'training_method': 'walk_stop_action_distillation' if stop_metrics is not None else 'walk_action_distillation',
    }, path)


def run(args):
    cfg, train_cfg = task_registry.get_cfgs(TASK)
    expert_cfg, expert_train_cfg = task_registry.get_cfgs(EXPERT_TASK)
    cfg.seed = args.seed
    if not args.walk_stop:
        cfg.stop.walk_only_probability = 1.0
    cfg.noise.add_noise = False
    cfg.domain_rand.push_robots = False
    cfg.domain_rand.randomize_friction = False
    env, _ = task_registry.make_env(name=TASK, args=args, env_cfg=cfg)
    if (env.num_obs, env.num_actions, env.num_dof) != (96, 29, 31):
        raise ValueError('Expected 96 student inputs, 29 actions and 31 simulated DOFs')

    if args.student:
        student = ActorCritic(96, 96, 29, **class_to_dict(train_cfg.policy)).to(env.device).eval()
        student.load_state_dict(torch.load(args.student, map_location=env.device)['model_state_dict'])
        results = evaluate_walk(env, student.act_inference, args.eval_seconds)
        report(f'Independent student ({args.eval_seconds:g} s)', results, env.num_envs)
        if args.walk_stop:
            report_stop('Independent student stop', evaluate_stop(env, student.act_inference), env.num_envs)
        return

    teacher = ActorCritic(110, 110, 31, **class_to_dict(expert_train_cfg.policy)).to(env.device)
    teacher.load_state_dict(torch.load(args.teacher, map_location=env.device)['model_state_dict'])
    teacher.eval().requires_grad_(False)

    def teacher_action(_obs):
        return teacher.act_inference(build_teacher_observations(env, expert_cfg))[
            :, env.policy_dof_indices
        ].clamp(-cfg.normalization.clip_actions, cfg.normalization.clip_actions)

    baseline = evaluate_walk(env, teacher_action)
    report('Teacher with neutral neck', baseline, env.num_envs)
    if any(vx < 0.65 * speed or alive < 0.9 * env.num_envs
           for speed, (vx, alive) in zip(SPEEDS, baseline)):
        raise RuntimeError('Teacher baseline did not pass; refusing to train on these rollouts')
    if args.walk_stop:
        baseline_stop = evaluate_stop(env, teacher_action)
        report_stop('Teacher stop with neutral neck', baseline_stop, env.num_envs)
        if any(held < 0.7 * env.num_envs for held, _ in baseline_stop):
            raise RuntimeError('Teacher stop baseline did not pass')
    if args.baseline_only:
        return

    student = ActorCritic(96, 96, 29, **class_to_dict(train_cfg.policy)).to(env.device)
    start_round = 0
    if args.init_student:
        checkpoint = torch.load(args.init_student, map_location=env.device)
        student.load_state_dict(checkpoint['model_state_dict'])
        start_round = int(checkpoint['iter'])
        print(f'Loaded student round {start_round} from {args.init_student}; '
              f'new Adam optimizer, training through round {start_round + args.rounds}', flush=True)
    optimizer = torch.optim.Adam(student.actor.parameters(), lr=3e-4)
    mode = 'walk_stop' if args.walk_stop else 'walk'
    run_dir = ROOT / 'logs/elf3_ros96_student' / (datetime.now().strftime('%Y%m%d_%H%M%S_%f_') + mode)
    run_dir.mkdir(parents=True)
    print(f'Student checkpoints: {run_dir}', flush=True)
    history = deque(maxlen=8)
    scale = None
    best_score = -float('inf')
    best_joint_score = -float('inf')
    obs, _ = env.reset()
    for local_round in range(1, args.rounds + 1):
        round_id = start_round + local_round
        beta = max(0.0, 1.0 - (local_round - 1) / 10.0)
        with torch.no_grad():
            x = torch.empty((args.steps, env.num_envs, 96), device=env.device)
            y = torch.empty((args.steps, env.num_envs, 29), device=env.device)
            stages = torch.empty((args.steps, env.num_envs), dtype=torch.long, device=env.device)
            for i in range(args.steps):
                target = teacher_action(obs)
                x[i].copy_(obs)
                y[i].copy_(target)
                if args.walk_stop:
                    stages[i].copy_(env.stop_stage)
                if beta == 1.0:
                    action = target
                else:
                    predicted = student.act_inference(obs / scale)
                    mask = torch.rand((env.num_envs, 1), device=env.device) < beta
                    action = torch.where(mask, target, predicted)
                obs, _, _, _, _ = env.step(action)
            groups = [(stages.flatten() == stage).nonzero().flatten() for stage in range(3)] if args.walk_stop else []
            history.append((x.flatten(0, 1), y.flatten(0, 1), [ids for ids in groups if ids.numel()]))
            if scale is None:
                scale = history[0][0].std(dim=0, unbiased=False).clamp_min(0.1)
                if args.init_student:
                    # 存档输入是原始单位；训练用 obs / scale，须恢复等价权重。
                    student.actor[0].weight.mul_(scale)

        # 始终保留首批专家行走样本，同时用新轨迹覆盖学生出现的偏差。
        if local_round == 1:
            demo = history[0]
            if args.walk_stop:
                walk_ids = groups[env.WALK]
                demo = (demo[0][walk_ids], demo[1][walk_ids], [])
        losses = []
        for update in range(args.updates):
            from_demo = update % 4 == 0
            xb, yb = sample_rollout(demo if from_demo else history[update % len(history)],
                                    args.walk_stop and not from_demo)
            loss = F.mse_loss(student.act_inference(xb / scale), yb)
            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            optimizer.step()
            losses.append(loss.detach())
        print(f'round={round_id}/{start_round + args.rounds}, teacher_fraction={beta:.2f}, '
              f'imitation_mse={torch.stack(losses).mean().item():.5f}', flush=True)

        if local_round in (1, args.rounds) or local_round % args.eval_every == 0:
            results = evaluate_walk(env, lambda x: student.act_inference(x / scale))
            report(f'Round {round_id} student, no teacher', results, env.num_envs)
            stop_results = None
            if args.walk_stop:
                stop_results = evaluate_stop(env, lambda x: student.act_inference(x / scale))
                report_stop(f'Round {round_id} student stop', stop_results, env.num_envs)
            # 对实际速度高于或低于指令都扣分，避免把超速误选为最佳。
            score = 1 - max(abs(vx - speed) / speed for speed, (vx, _) in zip(SPEEDS, results))
            score -= 2 * (1 - min(alive for _, alive in results) / env.num_envs)
            if score > best_score:
                best_score = score
                save_student(run_dir / 'model_best_walk.pt', student, scale, args.teacher, round_id, results, stop_results)
            if stop_results is not None:
                joint_score = score + min(held for held, _ in stop_results) / env.num_envs
                walk_ok = all(abs(vx - speed) <= 0.30 * speed and alive >= 0.90 * env.num_envs
                              for speed, (vx, alive) in zip(SPEEDS, results))
                if walk_ok and joint_score > best_joint_score:
                    best_joint_score = joint_score
                    save_student(run_dir / 'model_best_walk_stop.pt', student, scale, args.teacher, round_id, results, stop_results)
            path = run_dir / f'model_{round_id}.pt'
            save_student(path, student, scale, args.teacher, round_id, results, stop_results)
            print(f'Saved {path}', flush=True)
            obs, _ = env.reset()


def parse_args():
    args = gymutil.parse_arguments(description=__doc__, custom_parameters=[
        {'name': '--num_envs', 'type': int, 'default': 128},
        {'name': '--seed', 'type': int, 'default': 42},
        {'name': '--teacher', 'type': Path, 'default': EXPERT},
        {'name': '--student', 'type': Path, 'help': '仅独立评估学生 checkpoint'},
        {'name': '--init_student', 'type': Path, 'help': '从学生 checkpoint 权重继续蒸馏'},
        {'name': '--eval_seconds', 'type': float, 'default': 4.0, 'help': '独立评估时每档行走时长'},
        {'name': '--baseline_only', 'action': 'store_true'},
        {'name': '--walk_stop', 'action': 'store_true', 'help': '混合训练或评估行走、停步和站立'},
        {'name': '--rounds', 'type': int, 'default': 30},
        {'name': '--steps', 'type': int, 'default': 256},
        {'name': '--updates', 'type': int, 'default': 256},
        {'name': '--eval_every', 'type': int, 'default': 5},
        {'name': '--headless', 'action': 'store_true'},
    ])
    if args.init_student and (args.student or args.baseline_only):
        raise ValueError('--init_student is for training, not evaluation')
    if min(args.num_envs, args.rounds, args.steps, args.updates, args.eval_every) < 1:
        raise ValueError('Environment and training counts must be positive')
    args.sim_device = f'cuda:{args.compute_device_id}' if args.sim_device_type == 'cuda' else 'cpu'
    return args


if __name__ == '__main__':
    run(parse_args())
