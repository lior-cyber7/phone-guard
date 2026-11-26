"""Jinja2 template renderer with pure-stdlib autoescaping fallback when Jinja2 is absent."""

from __future__ import annotations

import ast
import html
import json
import operator
from pathlib import Path
import re
from typing import Any, Optional

try:
    import jinja2  # type: ignore
except ModuleNotFoundError:  # pragma: no cover
    jinja2 = None  # type: ignore


_TAG_PATTERN = re.compile(r"(\{\{.*?\}\}|\{%.*?%\}|\{#.*?#\})", re.DOTALL)
_CMP_OPS = {
    ast.Eq: operator.eq,
    ast.NotEq: operator.ne,
    ast.Lt: operator.lt,
    ast.LtE: operator.le,
    ast.Gt: operator.gt,
    ast.GtE: operator.ge,
}


class _TemplateSyntaxError(ValueError):
    pass


def _resolve_expr(expr: str, ctx: dict[str, Any]) -> Any:
    """Safely evaluate simple Jinja2 expressions (dotted attrs, dict keys, literals, filters)."""
    parts = [p.strip() for p in expr.split("|")]
    val = _eval_simple_python(parts[0], ctx)
    for filt in parts[1:]:
        if filt == "tojson":
            return ("__SAFE__", json.dumps(val, ensure_ascii=False).replace("<", "\\u003c").replace(">", "\\u003e"))
        if filt == "safe":
            return ("__SAFE__", "" if val is None else str(val))
        if filt == "length":
            val = len(val) if val is not None else 0
        elif filt == "upper":
            val = str(val).upper()
        elif filt == "lower":
            val = str(val).lower()
    return val


def _eval_simple_python(expr: str, ctx: dict[str, Any]) -> Any:
    text = {"true": "True", "false": "False", "none": "None", "null": "None"}.get(expr.strip(), expr.strip())
    return _eval_ast_node(ast.parse(text, mode="eval").body, ctx)


def _eval_ast_node(node: ast.AST, ctx: dict[str, Any]) -> Any:
    if isinstance(node, ast.Constant):
        return node.value
    if isinstance(node, ast.Name):
        return {"True": True, "False": False, "None": None}.get(node.id) if node.id in {"True", "False", "None"} else ctx.get(node.id)
    if isinstance(node, ast.Attribute):
        target = _eval_ast_node(node.value, ctx)
        if target is None:
            return None
        return target.get(node.attr) if isinstance(target, dict) else getattr(target, node.attr, None)
    if isinstance(node, ast.Subscript):
        target, key = _eval_ast_node(node.value, ctx), _eval_ast_node(node.slice, ctx)
        try:
            return None if target is None else target[key]
        except (KeyError, IndexError, TypeError):
            return None
    if isinstance(node, ast.List):
        return [_eval_ast_node(e, ctx) for e in node.elts]
    if isinstance(node, ast.Tuple):
        return tuple(_eval_ast_node(e, ctx) for e in node.elts)
    if isinstance(node, ast.UnaryOp):
        val = _eval_ast_node(node.operand, ctx)
        if isinstance(node.op, ast.Not):
            return not val
        if isinstance(node.op, ast.USub):
            return -val
    if isinstance(node, ast.BoolOp):
        is_and = isinstance(node.op, ast.And)
        res: Any = is_and
        for v in node.values:
            res = _eval_ast_node(v, ctx)
            if (not res) if is_and else res:
                return res
        return res
    if isinstance(node, ast.Compare):
        left = _eval_ast_node(node.left, ctx)
        for op, comp in zip(node.ops, node.comparators):
            right = _eval_ast_node(comp, ctx)
            if type(op) in _CMP_OPS:
                ok = _CMP_OPS[type(op)](left, right)
            elif isinstance(op, ast.In):
                ok = left in right if right is not None else False
            elif isinstance(op, ast.NotIn):
                ok = left not in right if right is not None else True
            else:
                ok = False
            if not ok:
                return False
            left = right
        return True
    if isinstance(node, ast.IfExp):
        return _eval_ast_node(node.body if _eval_ast_node(node.test, ctx) else node.orelse, ctx)
    raise _TemplateSyntaxError(f"Unsupported template expression: {ast.dump(node)}")


class _FallbackTemplateRenderer:
    """Minimal, XSS-safe template renderer supporting Jinja2 extends/block/if/for/escaping."""

    def __init__(self, templates_dir: Path) -> None:
        self._dir = templates_dir

    def _tokenize(self, text: str) -> list[tuple[str, str]]:
        tokens: list[tuple[str, str]] = []
        pos = 0
        for match in _TAG_PATTERN.finditer(text):
            if match.start() > pos:
                tokens.append(("TEXT", text[pos:match.start()]))
            raw = match.group(0)
            if raw.startswith("{{"):
                tokens.append(("VAR", raw[2:-2].strip()))
            elif raw.startswith("{%"):
                tokens.append(("TAG", raw[2:-2].strip()))
            pos = match.end()
        if pos < len(text):
            tokens.append(("TEXT", text[pos:]))
        return tokens

    def _parse_block_nodes(
        self, tokens: list[tuple[str, str]], idx: int = 0, stop_tags: tuple[str, ...] = ()
    ) -> tuple[list[tuple[Any, ...]], int, Optional[str]]:
        nodes: list[tuple[Any, ...]] = []
        while idx < len(tokens):
            kind, val = tokens[idx]
            if kind == "TAG":
                head = val.split()[0]
                if head in stop_tags:
                    return nodes, idx + 1, val
                if head == "block":
                    body, idx, _ = self._parse_block_nodes(tokens, idx + 1, ("endblock",))
                    nodes.append(("BLOCK", val.split()[1], body))
                    continue
                if head == "for":
                    m = re.match(r"for\s+(\w+)\s+in\s+(.+)$", val)
                    if not m:
                        raise _TemplateSyntaxError(f"Invalid for tag: {val}")
                    body, idx, _ = self._parse_block_nodes(tokens, idx + 1, ("endfor",))
                    nodes.append(("FOR", m.group(1), m.group(2), body))
                    continue
                if head == "if":
                    branches: list[tuple[Optional[str], list[tuple[Any, ...]]]] = []
                    cond_expr: Optional[str] = val[2:].strip()
                    end_tag: Optional[str] = None
                    while cond_expr is not None:
                        start_idx = idx + 1 if not branches else idx
                        body, idx, end_tag = self._parse_block_nodes(tokens, start_idx, ("elif", "else", "endif"))
                        branches.append((cond_expr, body))
                        cond_expr = end_tag[4:].strip() if (end_tag and end_tag.startswith("elif")) else None
                    if end_tag and end_tag.startswith("else"):
                        body, idx, _ = self._parse_block_nodes(tokens, idx, ("endif",))
                        branches.append((None, body))
                    nodes.append(("IF", branches))
                    continue
                if head == "extends":
                    nodes.append(("EXTENDS", val[7:].strip().strip("\"'")))
                    idx += 1
                    continue
            nodes.append((kind, val))
            idx += 1
        return nodes, idx, None

    def _render_nodes(self, nodes: list[tuple[Any, ...]], ctx: dict[str, Any], blocks: dict[str, list[tuple[Any, ...]]]) -> str:
        out: list[str] = []
        for node in nodes:
            kind = node[0]
            if kind == "TEXT":
                out.append(node[1])
            elif kind == "VAR":
                val = _resolve_expr(node[1], ctx)
                if isinstance(val, tuple) and len(val) == 2 and val[0] == "__SAFE__":
                    out.append(val[1])
                elif val is not None:
                    out.append(html.escape(str(val), quote=True))
            elif kind == "BLOCK":
                out.append(self._render_nodes(blocks.get(node[1], node[2]), ctx, blocks))
            elif kind == "FOR":
                var_name, iter_expr, body = node[1], node[2], node[3]
                prev_val, had_prev = ctx.get(var_name), var_name in ctx
                for item in _eval_simple_python(iter_expr, ctx) or ():
                    ctx[var_name] = item
                    out.append(self._render_nodes(body, ctx, blocks))
                if had_prev:
                    ctx[var_name] = prev_val
                else:
                    ctx.pop(var_name, None)
            elif kind == "IF":
                for cond_expr, branch_body in node[1]:
                    if cond_expr is None or bool(_eval_simple_python(cond_expr, ctx)):
                        out.append(self._render_nodes(branch_body, ctx, blocks))
                        break
        return "".join(out)

    def render(self, template_name: str, context: dict[str, Any]) -> str:
        nodes, _, _ = self._parse_block_nodes(self._tokenize((self._dir / template_name).read_text(encoding="utf-8")))
        extends_name = next((n[1] for n in nodes if n[0] == "EXTENDS"), None)
        child_blocks = {n[1]: n[2] for n in nodes if n[0] == "BLOCK"}
        ctx = dict(context)
        if extends_name:
            parent_nodes, _, _ = self._parse_block_nodes(self._tokenize((self._dir / extends_name).read_text(encoding="utf-8")))
            return self._render_nodes(parent_nodes, ctx, child_blocks)
        return self._render_nodes(nodes, ctx, child_blocks)


class TemplateRenderer:
    """Unified renderer delegating to Jinja2 when installed or safe stdlib fallback otherwise."""

    def __init__(self, templates_dir: Path) -> None:
        self._dir = Path(templates_dir)
        if jinja2 is not None:
            self._env = jinja2.Environment(
                loader=jinja2.FileSystemLoader(str(self._dir)),
                autoescape=jinja2.select_autoescape(["html", "xml"]),
            )
            self._fallback = None
        else:
            self._env = None
            self._fallback = _FallbackTemplateRenderer(self._dir)

    def render(self, template_name: str, context: dict[str, Any]) -> str:
        if self._env is not None:
            return self._env.get_template(template_name).render(**context)
        assert self._fallback is not None
        return self._fallback.render(template_name, context)
