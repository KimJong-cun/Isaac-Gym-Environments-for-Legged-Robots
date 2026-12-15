import csv
import math
from pathlib import Path

from isaacgym import gymutil
from legged_gym.envs import task_registry
from legged_gym.utils.helpers import class_to_dict

import matplotlib
import numpy as np
import torch
from rsl_rl.modules import ActorCritic

matplotlib.use("Agg")
from matplotlib import pyplot as plt


def configure_evaluation(args):
    env_cfg, train_cfg = task_registry.get_cfgs("go1")
    env_cfg.seed = args.seed
    env_cfg.commands.curriculum = False
    env_cfg.commands.heading_command = False
    env_cfg.commands.ranges.lin_vel_x = [args.speed, args.speed]
    env_cfg.commands.ranges.lin_vel_y = [0.0, 0.0]
    env_cfg.commands.ranges.ang_vel_yaw = [0.0, 0.0]
    env_cfg.noise.add_noise = False
    env_cfg.domain_rand.randomize_friction = False
    env_cfg.domain_rand.randomize_base_mass = False
    env_cfg.domain_rand.push_robots = False
    args.headless = True
    args.num_envs = 1
    env, _ = task_registry.make_env(name="go1", args=args, env_cfg=env_cfg)
    policy = ActorCritic(env.num_obs, env.num_obs, env.num_actions, **class_to_dict(train_cfg.policy))
    checkpoint = torch.load(args.checkpoint, map_location="cpu", weights_only=True)
    policy.load_state_dict(checkpoint["model_state_dict"])
    return env, policy.to(env.device).eval()


@torch.no_grad()
def evaluate(env, policy, episode_count):
    """从完整回合开始采样，区分提前终止和正常到时。"""
    observations, _ = env.reset()
    if not env.reset_buf[0].item():
        print("跳过包含初始化零动作的首个回合……", flush=True)
        while not env.reset_buf[0].item():
            observations, _, _, _, _ = env.step(policy.act_inference(observations))

    traces, summaries = [], []
    for episode in range(1, episode_count + 1):
        samples = []
        while True:
            target_vx = env.commands[0, 0].item()
            observations, _, rewards, dones, _ = env.step(policy.act_inference(observations))
            actual_vx, actual_vy = env.base_lin_vel[0, :2].tolist()
            samples.append((target_vx, actual_vx, actual_vy, rewards[0].item()))
            if dones[0].item():
                break

        trace = np.asarray(samples)
        target, actual, lateral, rewards = trace.T
        summary = {
            "episode": episode,
            "target_vx_mps": target.mean(),
            "mean_vx_mps": actual.mean(),
            "vx_mae_mps": np.abs(actual - target).mean(),
            "mean_abs_vy_mps": np.abs(lateral).mean(),
            "target_length_s": env.max_episode_length_s,
            "actual_length_s": len(trace) * env.dt,
            "actual_steps": len(trace),
            "end_reason": "time_limit" if env.time_out_buf[0].item() else "body_contact",
            "episode_return": rewards.sum(),
        }
        traces.append(trace)
        summaries.append(summary)
        print(f"回合 {episode}/{episode_count}：{summary['actual_length_s']:.2f} s，"
              f"速度 MAE {summary['vx_mae_mps']:.3f} m/s，{summary['end_reason']}", flush=True)
    return traces, summaries


def save_report(traces, summaries, dt, args):
    args.output_dir.mkdir(parents=True, exist_ok=True)
    with (args.output_dir / "episodes.csv").open("w", newline="", encoding="utf-8") as csv_file:
        writer = csv.DictWriter(csv_file, fieldnames=list(summaries[0]))
        writer.writeheader()
        writer.writerows(summaries)

    figure, (speed_axis, length_axis, table_axis) = plt.subplots(
        3, 1, figsize=(11, 8), gridspec_kw={"height_ratios": [3, 2, 1]}, constrained_layout=True,
    )
    elapsed_steps = 0
    for index, trace in enumerate(traces):
        time = (elapsed_steps + np.arange(1, len(trace) + 1)) * dt
        if index:
            speed_axis.axvline(elapsed_steps * dt, color="0.75", linewidth=0.8)
        speed_axis.plot(time, trace[:, 1], color="tab:blue", label="Actual vx" if not index else None)
        elapsed_steps += len(trace)
    speed_axis.axhline(summaries[0]["target_vx_mps"], color="tab:orange", linestyle="--", label="Target vx")
    speed_axis.set(xlabel="Evaluation time (s); gray lines mark resets", ylabel="Body-frame vx (m/s)")
    speed_axis.legend()

    lengths = [row["actual_length_s"] for row in summaries]
    completed = [row["end_reason"] == "time_limit" for row in summaries]
    episodes = np.arange(1, len(summaries) + 1)
    length_axis.bar(episodes, lengths, color=["tab:green" if done else "tab:red" for done in completed])
    length_axis.axhline(summaries[0]["target_length_s"], color="tab:orange", linestyle="--", label="Target length")
    length_axis.set(xlabel="Episode (green: time limit, red: body contact)", ylabel="Length (s)")
    if len(episodes) <= 20:
        length_axis.set_xticks(episodes)
    length_axis.legend()

    def episode_mean(key):
        return np.mean([row[key] for row in summaries])

    table_axis.axis("off")
    table = table_axis.table(
        colLabels=["Mean vx (m/s)", "vx MAE (m/s)", "Mean |vy| (m/s)", "Time limit reached", "Mean return"],
        cellText=[[f"{episode_mean('mean_vx_mps'):.3f}", f"{episode_mean('vx_mae_mps'):.3f}",
                   f"{episode_mean('mean_abs_vy_mps'):.3f}", f"{sum(completed)}/{len(completed)}",
                   f"{episode_mean('episode_return'):.2f}"]],
        cellLoc="center", loc="center",
    )
    table.set_fontsize(10)
    table.scale(1, 1.5)
    figure.suptitle(f"Go1 plane evaluation | {args.checkpoint.name} | seed {args.seed}")
    figure.savefig(args.output_dir / "report.png", dpi=150)
    plt.close(figure)


def main():
    args = gymutil.parse_arguments(
        description="在平地用固定速度评估一台 Go1，输出 PNG 图和 CSV 表。",
        custom_parameters=[
            {"name": "--checkpoint", "type": Path, "help": "Go1 模型 .pt 文件路径（必填）"},
            {"name": "--speed", "type": float, "default": 0.5, "help": "机身前向指令，单位 m/s"},
            {"name": "--episodes", "type": int, "default": 5, "help": "完整评估回合数"},
            {"name": "--seed", "type": int, "default": 42, "help": "评估随机种子"},
            {"name": "--output-dir", "type": Path, "default": Path("go1-evaluation"), "help": "报告输出目录"},
        ],
    )
    if args.checkpoint is None or not args.checkpoint.is_file():
        raise SystemExit("请用 --checkpoint 指定存在的 Go1 模型文件。")
    if args.episodes < 1:
        raise SystemExit("--episodes 必须大于 0。")
    if not math.isfinite(args.speed) or 0 < abs(args.speed) <= 0.2:
        raise SystemExit("--speed 必须是有限数，且为 0 或绝对值大于 0.2 m/s（Go1 会将低速指令清零）。")
    if args.flex:
        raise SystemExit("Go1 评估使用 PhysX，不支持 --flex。")

    env, policy = configure_evaluation(args)
    traces, summaries = evaluate(env, policy, args.episodes)
    save_report(traces, summaries, env.dt, args)
    print(f"报告已保存到 {args.output_dir.resolve()}：report.png、episodes.csv")


if __name__ == "__main__":
    main()
