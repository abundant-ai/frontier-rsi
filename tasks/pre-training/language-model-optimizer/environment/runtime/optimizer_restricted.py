"""Restricted Python loader for submitted optimizer implementations (`mode == 'updates'`).

Allows standard optimizer definitions (including `torch.optim.Optimizer` subclasses,
`with torch.no_grad():`, `self.*` state, math, and optional Triton kernels) while
blocking filesystem/network/process imports, reflection, metaclasses, and autograd
re-entry helpers before executing any submitted statement.
"""
import ast, builtins, math, types
from pathlib import Path
import torch

MAX_SOURCE_BYTES = 256 * 1024

BANNED_NAMES = frozenset({
    'getattr', 'setattr', 'delattr', 'eval', 'exec', 'compile',
    'globals', 'locals', 'vars', 'dir', 'type', 'object',
    'open', 'input', 'breakpoint', 'memoryview',
    '__import__', '__subclasses__', '__builtins__', '__globals__',
    '__code__', '__closure__', '__class__', '__bases__', '__mro__', '__dict__',
})

BANNED_ATTRS = frozenset({
    'gi_frame', 'gi_code', 'cr_frame', 'cr_code',
    'f_globals', 'f_locals', 'f_builtins', 'f_back', 'f_code',
    'tb_frame', 'tb_next', 'func_globals', 'func_code',
    'im_func', 'im_self', 'im_class', 'mro', 'subclasses', '_modules',
    'enable_grad', 'set_grad_enabled', 'inference_mode', 'autograd',
    'grad_fn', 'saved_tensors',
})

BANNED_NODES = (
    ast.Global, ast.Nonlocal, ast.Try, ast.TryStar,
    ast.AsyncWith, ast.AsyncFunctionDef, ast.Await,
    ast.Yield, ast.YieldFrom, ast.Delete,
)

TORCH_NAMES = (
    'Tensor', 'tensor', 'empty', 'empty_like', 'zeros', 'zeros_like',
    'ones', 'ones_like', 'full', 'full_like', 'arange', 'linspace', 'eye',
    'stack', 'cat', 'concat', 'matmul', 'mm', 'bmm', 'einsum', 'addmm',
    'sigmoid', 'softmax', 'log_softmax', 'exp', 'log', 'sqrt', 'rsqrt',
    'where', 'maximum', 'minimum', 'clamp', 'tril', 'triu', 'isfinite',
    'finfo', 'float32', 'float64', 'float16', 'bfloat16', 'int32', 'int64',
    'uint8', 'int8', 'long', 'bool', 'device', 'dtype', 'no_grad',
    'is_grad_enabled', 'argmax', 'argmin', 'topk', 'rand', 'randn',
    'randint', 'multinomial', 'nonzero', 'searchsorted',
    'dot', 'vdot', 'outer', 'norm', 'sign', 'abs', 'square', 'pow',
    'cos', 'sin', 'tanh', 'reciprocal', 'lerp', 'addcmul', 'addcdiv',
    'all', 'any', 'equal', 'allclose', 'is_floating_point', 'compile',
)

LINALG_NAMES = (
    'norm', 'vector_norm', 'matrix_norm', 'svd', 'svdvals', 'qr', 'eigh',
    'eigvalsh', 'cholesky', 'cholesky_ex', 'inv', 'pinv', 'solve',
    'matrix_power', 'diagonal', 'det', 'slogdet', 'cond',
)
MATH_NAMES = ('sqrt', 'exp', 'log', 'log2', 'log10', 'cos', 'sin', 'pi', 'ceil', 'floor', 'pow', 'fabs', 'isfinite')
TRITON_NAMES = ('jit', 'cdiv', 'next_power_of_2', 'autotune', 'Config', 'heuristics')
TL_NAMES = (
    'constexpr', 'arange', 'program_id', 'num_programs', 'load', 'store',
    'dot', 'full', 'zeros', 'exp', 'exp2', 'log', 'log2', 'sqrt', 'rsqrt',
    'sum', 'max', 'min', 'maximum', 'minimum', 'where', 'cast',
    'float16', 'bfloat16', 'float32', 'float64', 'int8', 'int16', 'int32',
    'int64', 'uint32', 'uint64', 'multiple_of', 'max_contiguous', 'assume',
    'static_range', 'range', 'trans', 'broadcast_to', 'advance',
    'make_block_ptr', 'inline_asm_elementwise', 'swizzle2d',
)
SAFE_BASES = frozenset({'torch.optim.Optimizer', 'Optimizer'})
SAFE_IMPORTS = frozenset({'torch', 'torch.optim', 'math', 'triton', 'triton.language'})


class Facade:
    __slots__ = ('_values',)

    def __init__(self, values):
        object.__setattr__(self, '_values', values)

    def __getattr__(self, name):
        values = object.__getattribute__(self, '_values')
        if name not in values:
            raise AttributeError('API not available: ' + name)
        return values[name]

    def __setattr__(self, name, value):
        raise TypeError('runtime namespaces are immutable')

    def __delattr__(self, name):
        raise TypeError('runtime namespaces are immutable')


def _optim_dict():
    result = {}
    for name in dir(torch.optim):
        if name.startswith('_'):
            continue
        val = getattr(torch.optim, name)
        if isinstance(val, type) and issubclass(val, torch.optim.Optimizer):
            result[name] = val
    return result


def _is_super_init_call(node):
    return (
        isinstance(node, ast.Attribute)
        and node.attr == '__init__'
        and isinstance(node.value, ast.Call)
        and isinstance(node.value.func, ast.Name)
        and node.value.func.id == 'super'
        and not node.value.args
        and not node.value.keywords
    )


def _walk_validate(node, *, inside_class=False, inside_method=False):
    if isinstance(node, BANNED_NODES):
        raise ValueError('unsupported optimizer syntax: ' + type(node).__name__)

    if isinstance(node, ast.Call) and _is_super_init_call(node.func):
        if not inside_method:
            raise ValueError('super().__init__ is only allowed inside class methods')
        for arg in node.args:
            _walk_validate(arg, inside_class=False, inside_method=inside_method)
        for kw in node.keywords:
            _walk_validate(kw.value, inside_class=False, inside_method=inside_method)
        return

    if isinstance(node, ast.Name):
        if node.id == 'super':
            raise ValueError('super is only allowed in super().__init__(...)')
        if node.id.startswith('__') or node.id in BANNED_NAMES:
            raise ValueError('disallowed name in optimizer: ' + node.id)

    elif isinstance(node, ast.Attribute):
        if node.attr in BANNED_ATTRS:
            raise ValueError('attribute outside optimizer API: ' + node.attr)
        if node.attr.startswith('__'):
            raise ValueError('dunder attribute outside optimizer API: ' + node.attr)

    elif isinstance(node, ast.FunctionDef):
        if node.name.startswith('__') and not (inside_class and node.name == '__init__'):
            raise ValueError('special methods are unavailable: ' + node.name)
        for child in ast.iter_child_nodes(node):
            _walk_validate(child, inside_class=False, inside_method=inside_class)
        return

    elif isinstance(node, ast.ClassDef):
        if node.keywords:
            raise ValueError('class keyword arguments are unavailable')
        for base in node.bases:
            if ast.unparse(base) not in SAFE_BASES:
                raise ValueError('unsupported optimizer base class: ' + ast.unparse(base))
        for child in node.decorator_list:
            _walk_validate(child, inside_class=inside_class, inside_method=inside_method)
        for child in node.bases:
            _walk_validate(child, inside_class=inside_class, inside_method=inside_method)
        for child in node.body:
            _walk_validate(child, inside_class=True, inside_method=False)
        return

    elif isinstance(node, ast.Import):
        for alias in node.names:
            if alias.name not in SAFE_IMPORTS:
                raise ValueError('import outside optimizer API: ' + alias.name)

    elif isinstance(node, ast.ImportFrom):
        if node.level or node.module not in SAFE_IMPORTS:
            raise ValueError('import outside optimizer API: ' + str(node.module))
        if node.module == 'torch':
            allowed = set(TORCH_NAMES) | {'optim', 'linalg'}
        elif node.module == 'torch.optim':
            allowed = set(_optim_dict().keys())
        elif node.module == 'math':
            allowed = set(MATH_NAMES)
        elif node.module == 'triton':
            allowed = set(TRITON_NAMES) | {'language'}
        else:
            allowed = set(TL_NAMES)
        for alias in node.names:
            if alias.name == '*' or alias.name not in allowed:
                raise ValueError('import outside optimizer API: ' + str(node.module) + '.' + alias.name)

    for child in ast.iter_child_nodes(node):
        _walk_validate(child, inside_class=inside_class, inside_method=inside_method)


def validate(source, required):
    if len(source.encode()) > MAX_SOURCE_BYTES:
        raise ValueError('candidate.py exceeds 256 KiB')
    tree = ast.parse(source)
    _walk_validate(tree, inside_class=False)
    names = {n.name for n in tree.body if isinstance(n, ast.FunctionDef)}
    if not set(required) <= names:
        raise ValueError(f'Required entrypoints: {required}')
    return tree


def _build_modules():
    optim_facade = Facade(_optim_dict())
    linalg_facade = Facade({name: getattr(torch.linalg, name) for name in LINALG_NAMES if hasattr(torch.linalg, name)})
    torch_api = {name: getattr(torch, name) for name in TORCH_NAMES if hasattr(torch, name)}
    torch_api['optim'] = optim_facade
    torch_api['linalg'] = linalg_facade
    torch_facade = Facade(torch_api)
    math_facade = Facade({name: getattr(math, name) for name in MATH_NAMES if hasattr(math, name)})
    return {
        'torch': torch_facade,
        'torch.optim': optim_facade,
        'math': math_facade,
    }


def _build_triton_module(name, fromlist):
    import triton
    import triton.language as tl

    language = Facade({n: getattr(tl, n) for n in TL_NAMES if hasattr(tl, n)})
    triton_api = Facade({**{n: getattr(triton, n) for n in TRITON_NAMES if hasattr(triton, n)}, 'language': language})
    if name == 'triton.language' and fromlist:
        return language
    return triton_api


def load(path, required):
    path = Path(path)
    source = path.read_text()
    tree = validate(source, required)
    modules = _build_modules()

    def importer(name, globals=None, locals=None, fromlist=(), level=0):
        if level:
            raise ImportError('relative imports are unavailable')
        if name in ('triton', 'triton.language'):
            return _build_triton_module(name, fromlist)
        if name not in modules:
            raise ImportError('module unavailable: ' + name)
        return modules[name]

    safe_names = (
        'range', 'len', 'min', 'max', 'sum', 'zip', 'enumerate', 'str',
        'sorted', 'reversed', 'next', 'iter', 'int', 'float', 'bool', 'abs',
        'round', 'pow', 'divmod', 'any', 'all', 'tuple', 'list', 'dict', 'set',
        'frozenset', 'slice', 'isinstance', 'ValueError', 'RuntimeError',
        'TypeError', 'KeyError', 'IndexError', 'staticmethod', 'super',
    )
    safe = {name: getattr(builtins, name) for name in safe_names}
    safe['__import__'] = importer
    safe['__build_class__'] = builtins.__build_class__
    scope = {'__builtins__': safe, '__name__': 'optimizer_submission', '__file__': str(path)}
    exec(compile(tree, str(path), 'exec'), scope, scope)
    return types.SimpleNamespace(**{name: scope[name] for name in required})
