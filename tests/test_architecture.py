"""架构约束：视觉 / 求解 / 执行三层只允许通过 contracts 通信。

这条测试就是「解耦成功」的定义。任何跨层 import 都会在这里失败。
"""

import ast
from pathlib import Path
import unittest

PACKAGE = "auction_advisor"
ROOT = Path(__file__).resolve().parent.parent / PACKAGE

LAYER_FILES = {
    "vision": ["vision"],
    "solver": ["solver"],
    "executor": ["executor"],
}
FORBIDDEN = {
    "vision": {"solver", "executor", "pipeline", "scanner", "desktop", "app", "action_hints"},
    "solver": {"vision", "executor", "pipeline", "scanner", "desktop", "app", "action_hints"},
    "executor": {"vision", "solver", "pipeline", "scanner", "desktop", "app", "action_hints"},
}


def _module_name(path: Path) -> str:
    rel = path.relative_to(ROOT.parent).with_suffix("")
    parts = list(rel.parts)
    if parts[-1] == "__init__":
        parts.pop()
    return ".".join(parts)


def _resolve(module: str, node: ast.ImportFrom) -> list[str]:
    if node.level:
        base = module.split(".")
        # level=1 指向当前包的 __init__，需要回退 level-1 个名字
        base = base[: len(base) - node.level]
        target = base + ([node.module] if node.module else [])
    else:
        target = (node.module or "").split(".")
    return [".".join(target)] if target and target[0] else []


def _imports_of(path: Path) -> list[str]:
    module = _module_name(path)
    tree = ast.parse(path.read_text(encoding="utf-8"))
    found: list[str] = []
    for node in ast.walk(tree):
        if isinstance(node, ast.ImportFrom):
            found.extend(_resolve(module, node))
        elif isinstance(node, ast.Import):
            for alias in node.names:
                if alias.name.startswith(PACKAGE):
                    found.append(alias.name)
    out = []
    for name in found:
        prefix = f"{PACKAGE}."
        if name.startswith(prefix):
            out.append(name[len(prefix):].split(".")[0])
    return out


class ArchitectureTests(unittest.TestCase):
    def test_layers_do_not_cross_import(self):
        violations = []
        for layer, dirs in LAYER_FILES.items():
            for directory in dirs:
                for path in sorted((ROOT / directory).rglob("*.py")):
                    for target in _imports_of(path):
                        if target in FORBIDDEN[layer]:
                            violations.append(
                                f"{path.relative_to(ROOT)} ({layer}) -> {target}"
                            )
        self.assertEqual(violations, [], "跨层 import：" + "; ".join(violations))

    def test_contracts_is_a_leaf(self):
        self.assertEqual(_imports_of(ROOT / "contracts.py"), [])

    def test_solver_does_not_touch_screen_primitives(self):
        banned = {"cv2", "PIL", "mss", "onnxruntime", "rapidocr_onnxruntime"}
        offenders = []
        for path in sorted((ROOT / "solver").rglob("*.py")):
            for node in ast.walk(ast.parse(path.read_text(encoding="utf-8"))):
                names = []
                if isinstance(node, ast.Import):
                    names = [a.name for a in node.names]
                elif isinstance(node, ast.ImportFrom) and node.module and not node.level:
                    names = [node.module]
                for name in names:
                    if name.split(".")[0] in banned:
                        offenders.append(f"{path.name}: {name}")
        self.assertEqual(offenders, [])

    def test_executor_only_consumes_actions(self):
        for path in sorted((ROOT / "executor").rglob("*.py")):
            source = path.read_text(encoding="utf-8")
            for token in ("re.search", "re.match", "headline"):
                self.assertNotIn(
                    token, source, f"{path.name} 不应再解析中文文案（发现 {token}）"
                )


if __name__ == "__main__":
    unittest.main()
