"""Small arithmetic interpreter. Model output never becomes executable Python."""

import ast
import hashlib
import operator

import numpy as np

FEATURES = set(
    "volume area mass pressure soft floor z height support weak buried relief gap edge center fill".split()
)
BINARY = {ast.Add: operator.add, ast.Sub: operator.sub, ast.Mult: operator.mul}
FUNCTIONS = {"min": np.minimum, "max": np.maximum, "abs": np.abs}


STUDY_FEATURES = FEATURES | {"remove", "strain", "rehandled"}


def parse_score(text, study=False, *, residual=False, joint=False):
    allowed = STUDY_FEATURES if study else FEATURES
    if residual:
        allowed = STUDY_FEATURES | {"has_place", "place_score", "remaining", "removals"}
    if joint:
        allowed = allowed | {"visible_max", "remaining", "removals"}
        if residual:
            allowed = allowed | {"fit_count"}
    if not isinstance(text, str) or not text or len(text) > 1800:
        raise ValueError("Invalid expression length")
    root = ast.parse(text.strip(), mode="eval").body
    nodes = list(ast.walk(root))
    if (
        len(nodes) > 500
        or sum(isinstance(n, (ast.BinOp, ast.UnaryOp, ast.Call)) for n in nodes) > 120
    ):
        raise ValueError("Expression is too complex")
    if not any(isinstance(n, ast.Name) and n.id in allowed for n in nodes):
        raise ValueError("Score must use a feature")
    evaluate_score(root, dict.fromkeys(allowed, 0.5))
    return root, hashlib.sha256(ast.dump(root).encode()).hexdigest()


def parse_residual(placement_digest, rules):
    if not isinstance(rules, dict) or set(rules) != {"gate", "rank"}:
        raise ValueError("Expected gate and rank expressions")
    gate, gate_digest = parse_score(rules["gate"], residual=True)
    rank, rank_digest = parse_score(rules["rank"], residual=True)
    identity = f"residual-v1:{placement_digest}:{gate_digest}:{rank_digest}"
    return gate, rank, hashlib.sha256(identity.encode()).hexdigest()


def parse_joint(placement_digest, rules):
    if not isinstance(rules, dict) or set(rules) != {"delta", "gate", "rank"}:
        raise ValueError("Expected delta, gate and rank expressions")
    delta, delta_digest = parse_score(rules["delta"], study=True, joint=True)
    gate, gate_digest = parse_score(rules["gate"], residual=True, joint=True)
    rank, rank_digest = parse_score(rules["rank"], residual=True, joint=True)
    identity = f"joint-v1:{placement_digest}:{delta_digest}:{gate_digest}:{rank_digest}"
    return delta, gate, rank, hashlib.sha256(identity.encode()).hexdigest()


def evaluate_score(node, values):
    def visit(n):
        if isinstance(n, ast.Name) and n.id in values:
            return values[n.id]
        if isinstance(n, ast.Constant) and type(n.value) in (float, int) and abs(n.value) <= 1e6:
            return float(n.value)
        if isinstance(n, ast.UnaryOp) and isinstance(n.op, (ast.UAdd, ast.USub)):
            return (-1 if isinstance(n.op, ast.USub) else 1) * visit(n.operand)
        if isinstance(n, ast.BinOp) and type(n.op) in BINARY:
            return BINARY[type(n.op)](visit(n.left), visit(n.right))
        if isinstance(n, ast.Call) and isinstance(n.func, ast.Name) and not n.keywords:
            name = n.func.id
            if name in FUNCTIONS and len(n.args) == (1 if name == "abs" else 2):
                return FUNCTIONS[name](*(visit(a) for a in n.args))
        raise ValueError("Unsupported score syntax")

    with np.errstate(over="raise", invalid="raise"):
        result = visit(node)
    if not np.isfinite(result).all():
        raise ValueError("Invalid score")
    return result
