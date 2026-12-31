"""GPU-free regression check for all three stream modes."""
import ast
import random
from collections import Counter
from pathlib import Path
from unittest import TestCase, main


def requests(tokenizer, seed, quick, smoke):
    return [(i,) for i in range(6 if smoke else 48)]


class LayoutTest(TestCase):
    def test_streams(self):
        service = Path(__file__).resolve().parents[1] / 'environment/runtime/prefill_decode_service.py'
        fn, = [n for n in ast.parse(service.read_text()).body
               if isinstance(n, ast.FunctionDef) and n.name == 'workload']
        ns = dict(requests=requests, random=random)
        exec(compile(ast.Module(body=[fn], type_ignores=[]), str(service), 'exec'), ns)
        workload = ns['workload']
        layouts = set()
        for seed in range(256):
            jobs = workload(None, seed)
            self.assertEqual(jobs, workload(None, seed))
            layout = tuple((len(p), n) for p, _, n in jobs)
            layouts.add(layout)
            self.assertEqual(Counter(layout), {(a, b): 4 for a in (512, 2048, 4096) for b in (16, 32)})
            self.assertEqual(len({p[0] for p, _, _ in jobs}), 24)
            for i, (_, arrival, _) in enumerate(jobs):
                if i < 4:
                    self.assertEqual(arrival, 0)
                else:
                    self.assertTrue((i-3)*.03 <= arrival <= (i-3)*.03+.01)
            for mode, lengths, count in [('smoke', (12, 24), 3), ('quick', (512, 2048, 4096), 4)]:
                small = workload(None, seed, **{mode: True})
                self.assertEqual(Counter((len(p), n) for p, _, n in small),
                                 {(a, count): 6 // len(lengths) for a in lengths})
        self.assertEqual(len(layouts), 256)
        for i in range(24):
            self.assertEqual(len({layout[i] for layout in layouts}), 6)


if __name__ == '__main__':
    main()
