"""Restricted arithmetic for scene files. No attributes, subscripts or names beyond a list."""

import ast, math
from functools import lru_cache


def noise(x, seed=0.0):
    """Smooth value noise in -1..1."""
    i = math.floor(x)
    f = x - i

    def h(n):
        v = math.sin(n * 127.1 + seed * 311.7 + 74.7) * 43758.5453
        return 2 * (v - math.floor(v)) - 1

    u = f * f * f * (f * (6 * f - 15) + 10)
    return h(i) + (h(i + 1) - h(i)) * u


def clamp(x, a=0.0, b=1.0):
    return max(a, min(b, x))


def smoothstep(a, b, x):
    u = clamp((x - a) / (b - a)) if b != a else float(x >= a)
    return u * u * (3 - 2 * u)


def power(a, b):
    if abs(b) > 64:
        raise ValueError("Exponent too large")
    v = a**b
    if isinstance(v, complex):
        raise ValueError("Root of a negative number")
    return v


FUNCTIONS = dict(
    sin=math.sin,
    cos=math.cos,
    tan=math.tan,
    atan2=math.atan2,
    sqrt=math.sqrt,
    exp=math.exp,
    log=math.log,
    floor=math.floor,
    ceil=math.ceil,
    abs=abs,
    min=min,
    max=max,
    pow=power,
    clamp=clamp,
    lerp=lambda a, b, u: a + (b - a) * u,
    step=lambda edge, x: float(x >= edge),
    smoothstep=smoothstep,
    noise=noise,
    pulse=lambda x, w=0.5: float(x % 1 < w),
)
CONSTANTS = dict(pi=math.pi, tau=math.tau)
ALLOWED = (
    ast.Expression, ast.BinOp, ast.UnaryOp, ast.BoolOp, ast.Compare, ast.IfExp,
    ast.Call, ast.Name, ast.Load, ast.Constant, ast.Add, ast.Sub, ast.Mult, ast.Div,
    ast.Mod, ast.Pow, ast.USub, ast.UAdd, ast.Not, ast.And, ast.Or, ast.Lt, ast.LtE,
    ast.Gt, ast.GtE, ast.Eq, ast.NotEq,
)  # fmt: skip


class Safe(ast.NodeTransformer):
    def visit_BinOp(self, node):
        self.generic_visit(node)
        if isinstance(node.op, ast.Pow):
            name = ast.Name("pow", ast.Load())
            return ast.Call(name, [node.left, node.right], [])
        return node

    def visit_Constant(self, node):
        if isinstance(node.value, bool) or not isinstance(node.value, (int, float)):
            raise ValueError("Expressions accept numbers only")
        return ast.Constant(float(node.value))


@lru_cache(2048)
def compiled(text):
    if len(text) > 500:
        raise ValueError("Expression is longer than 500 characters")
    try:
        tree = ast.parse(text, mode="eval")
    except SyntaxError as exc:
        raise ValueError(f"Invalid expression: {exc.msg}") from None
    nodes = list(ast.walk(tree))
    if len(nodes) > 250:
        raise ValueError("Expression is too complex")
    names = set()
    for n in nodes:
        if not isinstance(n, ALLOWED):
            raise ValueError(f"{type(n).__name__} is not allowed in expressions")
        if isinstance(n, ast.Call):
            if (
                not isinstance(n.func, ast.Name)
                or n.func.id not in FUNCTIONS
                or n.keywords
            ):
                raise ValueError("Unknown expression function")
        if isinstance(n, ast.Name) and n.id not in FUNCTIONS:
            names.add(n.id)
    code = compile(ast.fix_missing_locations(Safe().visit(tree)), "<scene>", "eval")
    return code, frozenset(names)


def evaluate(text, **names):
    """Evaluate arithmetic with t and scene variables. Always returns a finite float."""
    code, used = compiled(text)
    scope = {**CONSTANTS, **names}
    missing = used - set(scope)
    if missing:
        raise ValueError("Unknown expression name " + ", ".join(sorted(missing)))
    try:
        v = float(eval(code, {"__builtins__": {}, **FUNCTIONS}, scope))
    except (ArithmeticError, TypeError, ValueError) as exc:
        raise ValueError(f"Expression '{text[:60]}' failed: {exc}") from None
    if not math.isfinite(v):
        raise ValueError(f"Expression '{text[:60]}' is not finite")
    return v
