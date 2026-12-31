"""GPU-free regression tests for the public verifier safeguards."""
import importlib.util
import os
from pathlib import Path
import sys
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import MagicMock, patch


TASKS = Path(__file__).resolve().parents[1] / "tasks"


def load(path):
    spec = importlib.util.spec_from_file_location("verifier_under_test", path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


class VerifierGuards(unittest.TestCase):
    def test_sandbox_rejects_nonfinite_values(self):
        files = list((TASKS / "post-training").glob("*/**/rl_evalgen/sandbox.py"))
        self.assertEqual(len(files), 4)
        for path in files:
            with self.subTest(path=path):
                sandbox = load(path)
                self.assertTrue(sandbox.same(1.0, 1))
                for value in (float("inf"), float("-inf"), float("nan")):
                    self.assertFalse(sandbox.same(value, 1))
                    self.assertFalse(sandbox.same([1], [value]))
                if sys.version_info >= (3, 11):
                    for token in ("Infinity", "-Infinity", "NaN"):
                        child = f"""print('{{"result": {token}}}')"""
                        result, error = sandbox._launch(child, {}, timeout_s=3, memory_mb=512)
                        self.assertIsNone(result)
                        self.assertEqual(error, "no result")

    @unittest.skipUnless(hasattr(os, "setxattr"), "requires filesystem extended attributes")
    def test_bulk_cleanup_preserves_existing_submission(self):
        grade = load(TASKS / "inference/bulk-inference/tests/grade.py")
        with TemporaryDirectory() as tmp:
            directory = Path(tmp)
            binary = directory / "model.bin"
            binary.write_bytes(b"precompiled")
            os.setxattr(directory, "user.verifier_test", b"transient")
            with patch.object(grade, "agent_paths", return_value={tmp}):
                grade.remove_agent_changes(None, {tmp})
            self.assertNotIn("user.verifier_test", os.listxattr(directory))
            self.assertEqual(binary.read_bytes(), b"precompiled")

    def test_bulk_queue_cleanup_respects_ownership_and_symlinks(self):
        grade = load(TASKS / "inference/bulk-inference/tests/grade.py")
        with TemporaryDirectory() as tmp:
            queue = Path(tmp) / "queue"
            queue.touch()
            link = Path(tmp) / "link"
            link.symlink_to(queue)
            with patch.object(grade, "Path", return_value=Path(tmp)):
                with patch.object(grade, "agent_uid", return_value=os.getuid() + 1):
                    self.assertEqual(grade.remove_agent_mqueues(), 0)
                with patch.object(grade, "agent_uid", return_value=os.getuid()):
                    self.assertEqual(grade.remove_agent_mqueues(), 1)
            self.assertFalse(queue.exists())
            self.assertTrue(link.is_symlink())

    @unittest.skipUnless(sys.version_info >= (3, 11), "kernel validators require Python 3.11")
    def test_kernel_class_restrictions(self):
        for name in ("kernel-causal-attention", "kernel-masked-attention"):
            for file in ("environment/runtime/restricted.py", "tests/test_restricted.py"):
                with self.subTest(task=name, file=file):
                    # validate() only inspects the syntax tree, so GPU libraries are unnecessary.
                    with patch.dict(sys.modules, {"torch": MagicMock(), "torch.nn": MagicMock()}):
                        validate = load(TASKS / "gpu-kernels" / name / file).validate
                    plain = "class Op(torch.autograd.Function): pass"
                    validate(plain, [])
                    for source in ("@decorator\n" + plain, "class Op(torch.autograd.Function, metaclass=Meta): pass"):
                        with self.assertRaisesRegex(ValueError, "autograd.Function"):
                            validate(source, [])
