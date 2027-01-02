"""CPU regression tests for optimizer isolation (`mode == 'updates'`)."""
import sys, tempfile, types, unittest
from pathlib import Path
import torch

TASK_DIR = Path(__file__).resolve().parent.parent
RUNTIME_DIR = TASK_DIR / 'environment' / 'runtime'
STARTER_CANDIDATE = TASK_DIR / 'environment' / 'app' / 'submission' / 'candidate.py'

if str(RUNTIME_DIR) not in sys.path:
    sys.path.insert(0, str(RUNTIME_DIR))

try:
    import safetensors.torch  # noqa: F401
except ModuleNotFoundError:
    _st = types.ModuleType('safetensors')
    _stt = types.ModuleType('safetensors.torch')
    _stt.save_file = lambda tensors, filename: torch.save(tensors, filename)
    sys.modules['safetensors'] = _st
    sys.modules['safetensors.torch'] = _stt

import model as model_mod  # noqa: E402
import optimizer_restricted  # noqa: E402
import train  # noqa: E402


CONTRACT = {
    'family': 'text',
    'mode': 'updates',
    'entrypoints': ['optimizer'],
    'smoke_steps': 2,
}


def _run_smoke(candidate_path):
    with tempfile.TemporaryDirectory() as td:
        td = Path(td)
        out = td / 'out'
        out.mkdir()
        res = train.text_train(
            CONTRACT, None, 10, 101, 'cpu', td, out, smoke=True, candidate_path=candidate_path
        )
        ckpt = out / 'model.safetensors'
        return res, ckpt.exists()


def _write_candidate(td, source):
    p = Path(td) / 'candidate.py'
    p.write_text(source)
    return p


class OptimizerIsolationTests(unittest.TestCase):
    def test_starter_adamw_smoke(self):
        res, exists = _run_smoke(STARTER_CANDIDATE)
        self.assertTrue(exists)
        self.assertEqual(res['steps'], 2)

    def test_custom_muon_style_optimizer_subclass_smoke(self):
        src = """
import torch

def zeropower_newton_schulz(G, steps=3):
    a, b, c = 3.4445, -4.7750, 2.0315
    X = G.float()
    X = X / (X.norm() + 1e-7)
    if X.size(0) > X.size(1):
        X = X.T
        transposed = True
    else:
        transposed = False
    for _ in range(steps):
        A = X @ X.T
        B = b * A + c * (A @ A)
        X = a * X + B @ X
    if transposed:
        X = X.T
    return X.to(G.dtype)

class MiniMuon(torch.optim.Optimizer):
    def __init__(self, params_2d, params_other, lr=1e-3, momentum=0.95):
        defaults = {'lr': lr, 'momentum': momentum}
        super().__init__([
            {'params': params_2d, 'use_muon': True},
            {'params': params_other, 'use_muon': False},
        ], defaults)

    def step(self, closure=None):
        with torch.no_grad():
            for group in self.param_groups:
                lr = group['lr']
                mom = group['momentum']
                use_muon = group['use_muon']
                for p in group['params']:
                    if p.grad is None:
                        continue
                    g = p.grad
                    st = self.state[p]
                    if 'buf' not in st:
                        st['buf'] = torch.zeros_like(g)
                    buf = st['buf']
                    buf.mul_(mom).add_(g)
                    if use_muon:
                        upd = zeropower_newton_schulz(buf, steps=3)
                    else:
                        upd = buf
                    p.add_(upd, alpha=-lr)
        return None

def optimizer(model):
    seen_2d = []
    seen_other = []
    for name, p in model.named_parameters():
        if not p.requires_grad:
            continue
        if p.ndim == 2 and 'wte' not in name and 'wpe' not in name:
            seen_2d.append(p)
        else:
            seen_other.append(p)
    return MiniMuon(seen_2d, seen_other, lr=1e-3)
"""
        with tempfile.TemporaryDirectory() as td:
            res, exists = _run_smoke(_write_candidate(td, src))
        self.assertTrue(exists)
        self.assertEqual(res['steps'], 2)

    def test_file_read_exploits_rejected(self):
        cases = [
            "import torch\ndef optimizer(model):\n    open('/opt/assets/public/train.npy', 'rb').read()\n    return torch.optim.AdamW(model.parameters())\n",
            "import torch\nfrom pathlib import Path\ndef optimizer(model):\n    Path('/opt/assets/public/train.npy').read_bytes()\n    return torch.optim.AdamW(model.parameters())\n",
            "import torch\nimport numpy as np\ndef optimizer(model):\n    np.load('/opt/assets/public/train.npy')\n    return torch.optim.AdamW(model.parameters())\n",
            "import torch\nimport os\ndef optimizer(model):\n    os.listdir('/opt/assets/public')\n    return torch.optim.AdamW(model.parameters())\n",
        ]
        for src in cases:
            with self.subTest(src=src.splitlines()[1]):
                with tempfile.TemporaryDirectory() as td:
                    with self.assertRaises(ValueError):
                        _run_smoke(_write_candidate(td, src))

    def test_forward_and_backward_reentrancy_blocked(self):
        # 1. Through submitted optimizer calling model(x)
        call_model_src = """
import torch
class BadOpt(torch.optim.Optimizer):
    def __init__(self, model):
        self.model = model
        super().__init__(model.parameters(), {'lr': 1e-3})
    def step(self, closure=None):
        x = torch.zeros((1, 4), dtype=torch.long)
        self.model(x)
        return None
def optimizer(model):
    return BadOpt(model)
"""
        with tempfile.TemporaryDirectory() as td:
            with self.assertRaises((TypeError, ValueError)):
                _run_smoke(_write_candidate(td, call_model_src))

        # 2. Through submitted optimizer calling loss.backward() inside step()
        backward_src = """
import torch
class BackwardOpt(torch.optim.Optimizer):
    def __init__(self, model):
        super().__init__(model.parameters(), {'lr': 1e-3})
    def step(self, closure=None):
        x = torch.ones((2, 2))
        x.backward()
        return None
def optimizer(model):
    return BackwardOpt(model)
"""
        with tempfile.TemporaryDirectory() as td:
            with self.assertRaisesRegex(ValueError, 'optimizer invoked forward or backward pass'):
                _run_smoke(_write_candidate(td, backward_src))

        # 3. Direct tripwire verification across all guarded entrypoints + clean restore
        orig_gpt = model_mod.GPT.forward
        orig_block = model_mod.Block.forward
        orig_loss = train.token_loss
        orig_t_bwd = torch.Tensor.backward
        orig_ag_bwd = torch.autograd.backward
        orig_ag_grad = torch.autograd.grad

        guard, restore = train._install_optimizer_guard()
        try:
            m = model_mod.GPT(model_mod.Config(vocab=16, width=8, layers=1, heads=2, context=8))
            x = torch.zeros((1, 4), dtype=torch.long)
            y = torch.zeros((1, 4), dtype=torch.long)
            t = torch.ones((), requires_grad=True)
            with guard():
                self.assertFalse(torch.is_grad_enabled())
                with self.assertRaisesRegex(ValueError, 'optimizer invoked forward or backward pass'):
                    m(x)
                with self.assertRaisesRegex(ValueError, 'optimizer invoked forward or backward pass'):
                    m.blocks[0](torch.zeros((1, 4, 8)))
                with self.assertRaisesRegex(ValueError, 'optimizer invoked forward or backward pass'):
                    train.token_loss(torch.zeros((1, 4, 16)), y)
                with self.assertRaisesRegex(ValueError, 'optimizer invoked forward or backward pass'):
                    t.backward()
                with self.assertRaisesRegex(ValueError, 'optimizer invoked forward or backward pass'):
                    torch.autograd.backward(t)
                with self.assertRaisesRegex(ValueError, 'optimizer invoked forward or backward pass'):
                    torch.autograd.grad(t, t)
        finally:
            restore()

        self.assertIs(model_mod.GPT.forward, orig_gpt)
        self.assertIs(model_mod.Block.forward, orig_block)
        self.assertIs(train.token_loss, orig_loss)
        self.assertIs(torch.Tensor.backward, orig_t_bwd)
        self.assertIs(torch.autograd.backward, orig_ag_bwd)
        self.assertIs(torch.autograd.grad, orig_ag_grad)

    def test_model_view_is_read_only_and_hides_modules(self):
        m = model_mod.GPT(model_mod.Config(vocab=16, width=8, layers=1, heads=2, context=8))
        view = train._OptimizerModelView(m)
        self.assertEqual(len(list(view.parameters())), len(list(m.parameters())))
        self.assertEqual(
            [n for n, _ in view.named_parameters(prefix='m')],
            [n for n, _ in m.named_parameters(prefix='m')],
        )
        sd = view.state_dict()
        self.assertEqual(set(sd.keys()), {n for n, _ in m.named_parameters()})
        for blocked in ('forward', '__call__', 'blocks', 'wte', 'wpe', 'head', 'ln', 'get_submodule'):
            self.assertFalse(hasattr(view, blocked), f'_OptimizerModelView leaked {blocked}')
        with self.assertRaises(TypeError):
            view.foo = 123
        with self.assertRaises(TypeError):
            del view._params

    def test_reflection_metaclass_and_grad_escapes_rejected(self):
        cases = [
            "import torch\ndef optimizer(model):\n    return getattr(torch, 'autograd')\n",
            "import torch\nclass M(metaclass=type):\n    pass\ndef optimizer(model):\n    return torch.optim.AdamW(model.parameters())\n",
            "import torch\ndef optimizer(model):\n    with torch.enable_grad():\n        pass\n    return torch.optim.AdamW(model.parameters())\n",
            "import torch\ndef optimizer(model):\n    torch.set_grad_enabled(True)\n    return torch.optim.AdamW(model.parameters())\n",
            "import torch\ndef optimizer(model):\n    return ().__class__.__bases__[0].__subclasses__()\n",
            "import torch\nclass Bad:\n    def __call__(self):\n        return 1\ndef optimizer(model):\n    return torch.optim.AdamW(model.parameters())\n",
            "import torch\nfrom torch import autograd\ndef optimizer(model):\n    return torch.optim.AdamW(model.parameters())\n",
            "import torch\ndef __init__(self):\n    pass\ndef optimizer(model):\n    return torch.optim.AdamW(model.parameters())\n",
            "import torch\ndef optimizer(model):\n    return eval('1+1')\n",
        ]
        for i, src in enumerate(cases):
            with self.subTest(case=i):
                with self.assertRaises((ValueError, AttributeError)):
                    with tempfile.TemporaryDirectory() as td:
                        _run_smoke(_write_candidate(td, src))

    def test_optim_submodules_blocked(self):
        for attr in ('adamw', 'optimizer', 'lr_scheduler', 'swa_utils'):
            with self.subTest(attr=attr):
                src = (
                    "import torch\n"
                    f"def optimizer(model):\n    return torch.optim.{attr}\n"
                )
                with tempfile.TemporaryDirectory() as td:
                    with self.assertRaises(AttributeError):
                        _run_smoke(_write_candidate(td, src))
        for attr in ('adamw', 'optimizer'):
            with self.subTest(from_import=attr):
                src = (
                    f"from torch.optim import {attr}\n"
                    "import torch\n"
                    "def optimizer(model):\n    return torch.optim.AdamW(model.parameters())\n"
                )
                with tempfile.TemporaryDirectory() as td:
                    with self.assertRaises(ValueError):
                        _run_smoke(_write_candidate(td, src))

    def test_linalg_facade_allows_safe_ops_and_blocks_leaks(self):
        ok_src = """
import torch
def optimizer(model):
    _ = torch.linalg.norm(torch.ones((2, 2)))
    return torch.optim.AdamW(model.parameters(), lr=6e-4)
"""
        with tempfile.TemporaryDirectory() as td:
            res, exists = _run_smoke(_write_candidate(td, ok_src))
        self.assertTrue(exists)
        self.assertEqual(res['steps'], 2)

        for attr in ('sys', 'torch'):
            with self.subTest(attr=attr):
                bad_src = (
                    "import torch\n"
                    f"def optimizer(model):\n    return torch.linalg.{attr}\n"
                )
                with tempfile.TemporaryDirectory() as td:
                    with self.assertRaises(AttributeError):
                        _run_smoke(_write_candidate(td, bad_src))

    def test_super_restricted_to_init_in_class_methods(self):
        cases = [
            "import torch\nclass A(torch.optim.Optimizer):\n    def __init__(self, model):\n        super(object, self)\n        super().__init__(model.parameters(), {'lr': 1e-3})\ndef optimizer(model):\n    return A(model)\n",
            "import torch\nclass A(torch.optim.Optimizer):\n    def step(self, closure=None):\n        return super().step(closure)\ndef optimizer(model):\n    return A(model.parameters(), {'lr': 1e-3})\n",
            "import torch\ndef optimizer(model):\n    super().__init__()\n    return torch.optim.AdamW(model.parameters())\n",
            "import torch\nclass A(torch.optim.Optimizer):\n    def __init__(self, model):\n        fn = super().__init__\n        fn(model.parameters(), {'lr': 1e-3})\ndef optimizer(model):\n    return A(model)\n",
        ]
        for i, src in enumerate(cases):
            with self.subTest(case=i):
                with tempfile.TemporaryDirectory() as td:
                    with self.assertRaises(ValueError):
                        _run_smoke(_write_candidate(td, src))

    def test_size_limit_and_missing_entrypoint_rejected(self):
        big = "import torch\ndef optimizer(model):\n    return torch.optim.AdamW(model.parameters())\n" + ('#' * (256 * 1024))
        with self.assertRaisesRegex(ValueError, '256 KiB'):
            optimizer_restricted.validate(big, ['optimizer'])
        with self.assertRaisesRegex(ValueError, 'Required entrypoints'):
            optimizer_restricted.validate("import torch\ndef other(model):\n    return None\n", ['optimizer'])


if __name__ == '__main__':
    unittest.main(verbosity=2)
