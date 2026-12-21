"""Interpret numeric assignments on copies of named parameters. No Python execution."""
import ast
import hashlib
import math
import operator

LANGUAGE = """Write up to 32 Python-style assignments (8192 ASCII characters total). W['exact.parameter.name'] addresses a named floating parameter. Use literal integer indices, slices and commas, e.g. W['name'][0,:] *= 0.95. Operators = += -= *= /= and arithmetic + - * / with scalars or broadcastable tensors. Local variables store snapshots. Use x.mean(), x.mean(0), x.sum(dim=1), x.abs(), x.T or outer(vector1,vector2). No imports, loops, arbitrary calls, strings except parameter names, lists, gradients or architecture changes. Use direct writes to W, not variable slices. Limit 16 million elements per calculation, 128 million across parameters written. At least one stored coefficient must change. No nonfinite results."""

OPS = {ast.Add: operator.add, ast.Sub: operator.sub, ast.Mult: operator.mul,
       ast.Div: operator.truediv}
LIMIT = 16_000_000


def _integer(node):
    if node is None:
        return None
    if isinstance(node, ast.UnaryOp) and isinstance(node.op, ast.USub):
        return -_integer(node.operand)
    if isinstance(node, ast.Constant) and type(node.value) is int and abs(node.value) <= 10**9:
        return node.value
    raise ValueError("literal integer required")


def _index(node):
    if isinstance(node, ast.Tuple):
        return tuple(_index(x) for x in node.elts)
    if isinstance(node, ast.Slice):
        return slice(_integer(node.lower), _integer(node.upper), _integer(node.step))
    return _integer(node)


def _digest(t):
    import torch
    return hashlib.sha256(t.contiguous().reshape(-1).view(torch.uint8).numpy()).hexdigest()


class _Program:
    def __init__(self, model, torch):
        self.torch = torch
        self.params = dict(model.named_parameters())
        self.staged = {}
        self.locals = {}
        self.budget = 128_000_000

    def charge(self, n):
        self.budget -= n
        if n > LIMIT or self.budget < 0:
            raise ValueError("calculation budget exceeded")

    def parameter(self, node, writing=False):
        if not isinstance(node, ast.Subscript):
            raise ValueError("expected W['parameter']")
        if isinstance(node.value, ast.Name) and node.value.id == "W":
            if not isinstance(node.slice, ast.Constant) or type(node.slice.value) is not str:
                raise ValueError("expected literal parameter name")
            name = node.slice.value
            param = self.params.get(name)
            if param is None or not param.is_floating_point():
                raise ValueError(f"unknown floating parameter {name}")
            if writing and name not in self.staged:
                if param.numel()+sum(t.numel() for t in self.staged.values()) > 128_000_000:
                    raise ValueError("write budget exceeded")
                self.staged[name] = param.detach().to("cpu", copy=True)
            return self.staged.get(name, param)
        return self.parameter(node.value, writing)[_index(node.slice)]

    def binary(self, op, x, y):
        if type(op) not in OPS:
            raise ValueError("unsupported arithmetic")
        shape = self.torch.broadcast_shapes(getattr(x, "shape", ()), getattr(y, "shape", ()))
        self.charge(math.prod(shape))
        return OPS[type(op)](x, y)

    def expr(self, node):
        if isinstance(node, ast.Constant) and type(node.value) in (int, float):
            if not math.isfinite(node.value):
                raise ValueError("nonfinite literal")
            return float(node.value)
        if isinstance(node, ast.Name) and node.id in self.locals:
            return self.locals[node.id]
        if isinstance(node, ast.Subscript):
            root = node
            while isinstance(root, ast.Subscript):
                root = root.value
            if isinstance(root, ast.Name) and root.id == 'W':
                x = self.parameter(node)
                self.charge(x.numel())
                return x.detach().to("cpu", copy=True)
            return self.expr(node.value)[_index(node.slice)]
        if isinstance(node, ast.UnaryOp) and isinstance(node.op, (ast.USub, ast.UAdd)):
            return self.binary(node.op, 0., self.expr(node.operand))
        if isinstance(node, ast.BinOp):
            return self.binary(node.op, self.expr(node.left), self.expr(node.right))
        if isinstance(node, ast.Attribute) and node.attr == "T":
            x = self.expr(node.value)
            if x.ndim == 2:
                return x.T
        if isinstance(node, ast.Call):
            fn = node.func
            if isinstance(fn, ast.Name) and fn.id == "outer" and len(node.args)==2 and not node.keywords:
                x, y = map(self.expr, node.args)
                self.charge(x.numel()*y.numel())
                return self.torch.outer(x, y)
            if isinstance(fn, ast.Attribute):
                x = self.expr(fn.value)
                self.charge(x.numel())
                if fn.attr=="abs" and not node.args and not node.keywords:
                    return x.abs()
                if fn.attr in ("mean", "sum") and len(node.args)+len(node.keywords)<=1:
                    args = node.args
                    if node.keywords:
                        if node.keywords[0].arg!="dim":
                            raise ValueError("only dim is supported")
                        args = [node.keywords[0].value]
                    reduce = x.mean if fn.attr=="mean" else x.sum
                    return reduce(_integer(args[0])) if args else reduce()
        raise ValueError("unsupported expression")

    def statement(self, stmt):
        if isinstance(stmt, ast.Assign) and len(stmt.targets)==1:
            target = stmt.targets[0]
        elif isinstance(stmt, ast.AugAssign):
            target = stmt.target
        else:
            raise ValueError("expected one assignment")
        value = self.expr(stmt.value)
        if isinstance(target, ast.Name) and target.id!="W" and isinstance(stmt, ast.Assign):
            self.locals[target.id] = value
            return
        view = self.parameter(target, writing=True)
        if view.numel()==0:
            raise ValueError("empty slice")
        self.charge(view.numel())
        if isinstance(stmt, ast.AugAssign):
            value = self.binary(stmt.op, view, value)
        view.copy_(self.torch.as_tensor(value, dtype=view.dtype, device='cpu'))
        if not self.torch.isfinite(view).all():
            raise ValueError("nonfinite output")

    def commit(self):
        report, backups = {}, {}
        for name, after in self.staged.items():
            before = self.params[name].detach().to("cpu", copy=True)
            changed = int((before != after).sum())
            if changed:
                backups[name] = before
                report[name] = dict(before=_digest(before), after=_digest(after),
                                    shape=list(before.shape), changed=changed)
        if not report:
            raise ValueError("no coefficient changed")
        try:
            for name in report:
                self.params[name].copy_(self.staged[name])
        except BaseException:
            for name, backup in backups.items():
                self.params[name].copy_(backup)
            raise
        return report


def apply(model, code: str):
    import torch
    if type(code) is not str or len(code)>8192 or not code.isascii():
        raise ValueError("expected bounded ASCII program")
    try:
        tree = ast.parse(code)
        if len(tree.body)>32 or sum(1 for _ in ast.walk(tree))>1024:
            raise ValueError("program too large")
        with torch.no_grad():
            program = _Program(model, torch)
            for stmt in tree.body:
                program.statement(stmt)
            tensors = program.commit()
    except (SyntaxError, TypeError, AttributeError, IndexError, ArithmeticError, RuntimeError) as exc:
        raise ValueError(str(exc)) from exc
    return dict(code_sha256=hashlib.sha256(code.encode()).hexdigest(), tensors=tensors,
                changed=sum(r["changed"] for r in tensors.values()))
