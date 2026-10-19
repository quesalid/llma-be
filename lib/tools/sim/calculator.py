"""
    Esecutore dello strumento calcolo: espressioni aritmetiche valutate
    sull'albero sintattico, senza eval. Ammessi numeri, + - * / // % **,
    parentesi e le funzioni round, abs, min, max, sqrt; limiti sulle potenze
    perché un'espressione non blocchi il processo.
"""
import ast
import math
import operator

MAX_EXPONENT = 100
MAX_ABS = 1e100
MAX_LENGTH = 500

_BINARY = {
    ast.Add: operator.add, ast.Sub: operator.sub, ast.Mult: operator.mul, ast.Div: operator.truediv,
    ast.FloorDiv: operator.floordiv, ast.Mod: operator.mod, ast.Pow: operator.pow,
}
_UNARY = {ast.UAdd: operator.pos, ast.USub: operator.neg}
_FUNCTIONS = {"round": round, "abs": abs, "min": min, "max": max, "sqrt": math.sqrt}


class CalculationError(ValueError):
    pass


def calculate(expression: str) -> float | int:
    # Decimali con il punto: la virgola separa gli argomenti delle funzioni.
    text = str(expression).strip()
    if not text or len(text) > MAX_LENGTH:
        raise CalculationError("espressione vuota o troppo lunga")
    try:
        tree = ast.parse(text, mode="eval")
    except SyntaxError as exc:
        raise CalculationError(f"espressione non valida: {exc.msg}") from exc
    value = _eval(tree.body)
    if isinstance(value, float) and value.is_integer() and abs(value) < 1e15:
        return int(value)
    return value


def _eval(node):
    if isinstance(node, ast.Constant) and isinstance(node.value, (int, float)) and not isinstance(node.value, bool):
        return node.value
    if isinstance(node, ast.BinOp) and type(node.op) in _BINARY:
        left, right = _eval(node.left), _eval(node.right)
        if isinstance(node.op, ast.Pow) and (abs(right) > MAX_EXPONENT or abs(left) > MAX_ABS):
            raise CalculationError("potenza troppo grande")
        try:
            return _checked(_BINARY[type(node.op)](left, right))
        except ZeroDivisionError as exc:
            raise CalculationError("divisione per zero") from exc
    if isinstance(node, ast.UnaryOp) and type(node.op) in _UNARY:
        return _UNARY[type(node.op)](_eval(node.operand))
    if isinstance(node, ast.Call) and isinstance(node.func, ast.Name) and node.func.id in _FUNCTIONS and not node.keywords:
        args = [_eval(a) for a in node.args]
        try:
            return _checked(_FUNCTIONS[node.func.id](*args))
        except (TypeError, ValueError) as exc:
            raise CalculationError(f"argomenti non validi per {node.func.id}") from exc
    raise CalculationError("sono ammessi solo numeri, operatori aritmetici, parentesi e round/abs/min/max/sqrt")


def _checked(value):
    if isinstance(value, complex) or (isinstance(value, (int, float)) and abs(value) > MAX_ABS):
        raise CalculationError("risultato fuori dai limiti")
    return value
