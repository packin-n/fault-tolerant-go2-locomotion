"""CPU tests of the distillation set-up (no Isaac Lab):  PYTHONPATH=source python tests/test_distill.py

1. the teacher input is the student's frame followed by run T1's privileged inputs, 232 values;
2. a run-T1-style PPO checkpoint ("actor.*", no normalizer) loads as the frozen teacher of rsl_rl's
   StudentTeacherRecurrent, the student reads only the 45-D group, and its GRU state is reset per robot.
Part 2 needs tensordict (installed with Isaac Lab); it is skipped in the CPU-only environment.

Plain asserts (no pytest dependency); also collected by pytest if it is installed."""
import sys
from pathlib import Path

import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "source"))
from me5418_fault.terrain import TEACHER_EXTRA_DIM, TEACHER_FRAME_DIM, teacher_observation  # noqa: E402

N = 5


def test_teacher_observation_order_and_size():
    frame = torch.randn(N, TEACHER_FRAME_DIM)
    extras = torch.randn(N, TEACHER_EXTRA_DIM)
    obs = teacher_observation(frame, extras)
    assert obs.shape == (N, 232)
    assert torch.equal(obs[:, :45], frame) and torch.equal(obs[:, 45:], extras)


def test_teacher_observation_rejects_wrong_sizes():
    for f, e in ((44, TEACHER_EXTRA_DIM), (45, TEACHER_EXTRA_DIM - 1)):
        try:
            teacher_observation(torch.zeros(N, f), torch.zeros(N, e))
        except ValueError:
            continue
        raise AssertionError("wrong input size accepted")


def _student_teacher():
    from tensordict import TensorDict
    from rsl_rl.modules import StudentTeacherRecurrent
    torch.manual_seed(0)
    obs = TensorDict({"policy": torch.randn(N, 45), "teacher": torch.randn(N, 232)}, batch_size=[N])
    net = StudentTeacherRecurrent(obs, {"policy": ["policy"], "teacher": ["teacher"]}, 12,
                                  student_obs_normalization=True, teacher_obs_normalization=False,
                                  student_hidden_dims=[128, 128, 128], teacher_hidden_dims=[128, 128, 128],
                                  activation="elu", init_noise_std=0.1, rnn_type="gru", rnn_hidden_dim=256)
    return net, obs


def _t1_like_checkpoint():
    """Same keys and shapes as run T1's model_state_dict (actor 232-128-128-128-12, critic 290-...-1, std)."""
    g = torch.Generator().manual_seed(1)
    sd = {"std": torch.ones(12)}
    for name, dims in (("actor", (232, 128, 128, 128, 12)), ("critic", (290, 128, 128, 128, 1))):
        for k, (i, o) in enumerate(zip(dims[:-1], dims[1:])):
            sd[f"{name}.{2 * k}.weight"] = torch.randn(o, i, generator=g) * 0.1
            sd[f"{name}.{2 * k}.bias"] = torch.randn(o, generator=g) * 0.1
    return sd


def _actor_forward(sd, x):
    for k in range(4):
        x = x @ sd[f"actor.{2 * k}.weight"].T + sd[f"actor.{2 * k}.bias"]
        if k < 3:
            x = torch.nn.functional.elu(x)
    return x


def test_teacher_weights_load_and_student_ignores_teacher_input():
    net, obs = _student_teacher()
    sd = _t1_like_checkpoint()
    resumed = net.load_state_dict(sd)
    assert resumed is False and net.loaded_teacher
    # teacher reproduces the T1 actor on the teacher group
    assert torch.allclose(net.evaluate(obs), _actor_forward(sd, obs["teacher"]), atol=1e-5)
    # the student's action does not depend on the teacher group
    net.eval()
    with torch.no_grad():
        a1 = net.act_inference(obs)
        net.reset()
        obs2 = obs.clone(); obs2["teacher"] = torch.randn(N, 232)
        a2 = net.act_inference(obs2)
    assert torch.allclose(a1, a2)


def test_memory_reset_per_robot():
    net, obs = _student_teacher()
    net.load_state_dict(_t1_like_checkpoint())
    net.eval()
    with torch.no_grad():
        for _ in range(3):
            net.act_inference(obs)
        h = net.get_hidden_states()[0].clone()
        dones = torch.tensor([0, 1, 0, 0, 1])
        net.reset(dones)
        h2 = net.get_hidden_states()[0]
    assert torch.all(h2[:, dones == 1] == 0)
    assert torch.equal(h2[:, dones == 0], h[:, dones == 0])


if __name__ == "__main__":
    tests = [test_teacher_observation_order_and_size, test_teacher_observation_rejects_wrong_sizes]
    try:
        import tensordict  # noqa: F401
        tests += [test_teacher_weights_load_and_student_ignores_teacher_input, test_memory_reset_per_robot]
    except ImportError:
        print("tensordict not installed: rsl_rl student-teacher tests skipped")
    for t in tests:
        t()
        print("ok", t.__name__)
