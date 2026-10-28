"""Check release sources without training, inference, or clinical-data access."""

import ast
import hashlib
import importlib.util
import io
import json
from pathlib import Path
import re
import tokenize
import unittest

from project_paths import CODE_ROOT, DATA_ROOT


HAN = re.compile(r"[\u3400-\u9fff]")


class ReleaseTests(unittest.TestCase):
    def test_syntax_and_english_comments(self):
        for path in CODE_ROOT.rglob("*.py"):
            with self.subTest(path=path.relative_to(CODE_ROOT)):
                text = path.read_text(encoding="utf-8-sig")
                tree = ast.parse(text, filename=str(path))
                compile(tree, str(path), "exec")
                for token in tokenize.generate_tokens(io.StringIO(text).readline):
                    if token.type == tokenize.COMMENT:
                        self.assertFalse(HAN.search(token.string), (path, token.start))
                for node in ast.walk(tree):
                    if isinstance(node, (ast.Module, ast.ClassDef, ast.FunctionDef, ast.AsyncFunctionDef)):
                        self.assertFalse(HAN.search(ast.get_docstring(node) or ""), path)

    def test_source_manifest(self):
        manifest = json.loads((CODE_ROOT / "SOURCE_MANIFEST.json").read_text(encoding="utf-8"))
        paths = set()
        for item in manifest["files"]:
            relative = item["path"]
            self.assertNotIn(relative, paths)
            paths.add(relative)
            path = CODE_ROOT / relative
            self.assertTrue(path.is_file(), relative)
            self.assertEqual(hashlib.sha256(path.read_bytes()).hexdigest(), item["published_sha256"], relative)
        self.assertEqual(len(paths), 41)

    def test_no_private_data_or_local_executable_paths(self):
        allowed = {".py", ".cmd", ".md", ".txt", ".json", ".gitignore"}
        for path in CODE_ROOT.rglob("*"):
            if not path.is_file() or "__pycache__" in path.parts:
                continue
            self.assertTrue(path.suffix in allowed or path.name == ".gitignore", path)
            if path.suffix in {".py", ".cmd"}:
                text = path.read_text(encoding="utf-8-sig")
                self.assertIsNone(re.search(r"\b[A-Z]:[/\\](?:Users[/\\]|OT3\b)", text), path)
        self.assertFalse((CODE_ROOT / "data").exists())

    def test_dataset_configuration_and_stage_sources(self):
        spec = importlib.util.spec_from_file_location("release_pipeline", CODE_ROOT / "run_all_experiments.py")
        pipeline = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(pipeline)
        self.assertEqual(pipeline.TRAIN_CSV, DATA_ROOT / "advanced_clinical_data.csv")
        self.assertEqual(pipeline.TEST_CSV, DATA_ROOT / "advanced_test_clinical_data.csv")
        stages = pipeline.stages()
        self.assertEqual(len(stages), 59)
        for stage in stages:
            self.assertTrue(stage["script"].is_file(), stage["name"])
            self.assertTrue(stage["script"].resolve().is_relative_to(CODE_ROOT.resolve()))
        self.assertEqual(pipeline.MODEL_ROOT, CODE_ROOT)


if __name__ == "__main__":
    unittest.main(verbosity=2)
