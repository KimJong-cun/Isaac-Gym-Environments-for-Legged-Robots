"""导出 ELF3 ROS96 学生 Actor，附带 ROS2 控制器读取的关节参数。"""

import argparse
from pathlib import Path

import isaacgym  # Isaac Gym 必须先于 torch 加载。
import numpy as np
import onnx
from onnx.reference import ReferenceEvaluator
import torch

from legged_gym.envs.elf3.elf3_config import ELF3StopROS96Cfg, ELF3StopROS96CfgPPO
from legged_gym.envs.elf3.elf3_stop_ros96 import ROS_POLICY_JOINTS
from legged_gym.utils import class_to_dict
from rsl_rl.modules import ActorCritic


def verify(model, actor, metadata, default_pos, scale):
    onnx.checker.check_model(model, full_check=True)
    for values, name, width in ((model.graph.input, 'obs', 96), (model.graph.output, 'actions', 29)):
        value, = values
        tensor = value.type.tensor_type
        if (value.name, tensor.elem_type, [dim.dim_value for dim in tensor.shape.dim]) != (
            name, onnx.TensorProto.FLOAT, [1, width]
        ):
            raise ValueError(f'Unexpected ONNX interface for {name}')
    if {item.key: item.value for item in model.metadata_props} != metadata:
        raise ValueError('ONNX metadata does not match the export configuration')

    evaluator = ReferenceEvaluator(model)
    rng = np.random.default_rng(235)
    max_action_error = max_target_error = 0.0
    with torch.no_grad():
        for i in range(64):
            obs = np.zeros((1, 96), dtype=np.float32)
            obs[0, 5] = -1.0
            if i > 0:
                obs[0, :3] = rng.normal(0, 0.25, 3)
                obs[0, 6:35] = rng.normal(0, 0.2, 29)
                obs[0, 35:64] = rng.normal(0, 1.0, 29)
                obs[0, 64:93] = rng.normal(0, 1.0, 29)
                obs[0, 93] = (0.0, 0.25, 0.375, 0.5)[i % 4]
            expected = actor(torch.from_numpy(obs)).numpy()
            actual, = evaluator.run(['actions'], {'obs': obs})
            np.testing.assert_allclose(actual, expected, rtol=1e-5, atol=1e-5)
            expected_target = default_pos + expected * scale
            actual_target = default_pos + actual * scale
            np.testing.assert_allclose(actual_target, expected_target, rtol=1e-5, atol=1e-5)
            max_action_error = max(max_action_error, np.abs(actual - expected).max().item())
            max_target_error = max(max_target_error, np.abs(actual_target - expected_target).max().item())
    print(f'64 inputs: max action error={max_action_error:.3g}, max target error={max_target_error:.3g} rad')


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('checkpoint', type=Path)
    parser.add_argument('output', type=Path)
    args = parser.parse_args()
    if args.output.suffix != '.onnx' or args.output.exists():
        parser.error('Output must be a new .onnx file')

    cfg = ELF3StopROS96Cfg()
    policy = ActorCritic(96, 96, 29, **class_to_dict(ELF3StopROS96CfgPPO.policy))
    checkpoint = torch.load(args.checkpoint, map_location='cpu')
    policy.load_state_dict(checkpoint['model_state_dict'])
    actor = policy.actor.eval()

    def gain(values, name):
        matches = [value for key, value in values.items() if key in name]
        if len(matches) != 1:
            raise ValueError(f'Expected a single configured gain for {name}')
        return matches[0]

    names = ROS_POLICY_JOINTS
    default_pos = [cfg.init_state.default_joint_angles[name] for name in names]
    scale = [cfg.control.action_scale] * len(names)
    metadata = {
        'joint_names': ','.join(names),
        'default_joint_pos': repr(default_pos),
        'joint_stiffness': repr([gain(cfg.control.stiffness, name) for name in names]),
        'joint_damping': repr([gain(cfg.control.damping, name) for name in names]),
        'action_scale': repr(scale),
        'policy_dt_s': str(cfg.sim.dt * cfg.control.decimation),
        'source_iteration': str(checkpoint['iter']),
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    temporary = args.output.with_suffix('.onnx.tmp')
    try:
        # checkpoint 已将训练时的输入缩放折叠进 Actor，不再做额外归一化。
        torch.onnx.export(actor, torch.zeros(1, 96), str(temporary), opset_version=13,
                          input_names=['obs'], output_names=['actions'])
        model = onnx.load(temporary)
        onnx.helper.set_model_props(model, metadata)
        onnx.save(model, temporary)
        verify(onnx.load(temporary), actor, metadata, np.array(default_pos, np.float32), np.array(scale, np.float32))
        temporary.replace(args.output)
    finally:
        temporary.unlink(missing_ok=True)
    print(f'Exported {args.output}')


if __name__ == '__main__':
    main()
