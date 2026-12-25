import io
import runpy
import sys
import tempfile
import types
import unittest
from pathlib import Path
from unittest.mock import patch

SCRIPT = Path(__file__).resolve().parents[1] / "chatbot.py"


class CacheGuardTests(unittest.TestCase):
    def test_existing_cache_is_preserved(self):
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            cache = root / "cache"
            cache.mkdir()
            marker = cache / "keep.txt"
            marker.write_text("keep", encoding="utf-8")
            pdf = root / "input.pdf"
            pdf.touch()

            package = types.ModuleType("document_rag")
            package.__path__ = []
            rag_module = types.ModuleType("document_rag.rag")
            rag_module.RAG = object
            settings_module = types.ModuleType("document_rag.settings")
            settings_module.Settings = lambda: types.SimpleNamespace(DOCUMENT_RAG_VECTOR_DB_CACHE_DIR=str(cache))
            modules = {"document_rag": package, "document_rag.rag": rag_module, "document_rag.settings": settings_module}
            with patch.dict(sys.modules, modules), patch.object(sys, "argv", ["chatbot.py", str(pdf)]), patch("sys.stderr", new_callable=io.StringIO) as stderr:
                with self.assertRaises(SystemExit) as exc:
                    runpy.run_path(str(SCRIPT), run_name="__main__")
            self.assertEqual(exc.exception.code, 2)
            self.assertIn("Vector DB cache already exists", stderr.getvalue())
            self.assertEqual(marker.read_text(encoding="utf-8"), "keep")
    def test_fresh_cache_allows_ingestion(self):
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            cache = root / "new-cache"
            pdf = root / "input.pdf"
            pdf.touch()
            calls = []
            rag = types.SimpleNamespace(add_pdf_documents=lambda **kwargs: calls.append(kwargs))
            package = types.ModuleType("document_rag")
            package.__path__ = []
            rag_module = types.ModuleType("document_rag.rag")
            rag_module.RAG = types.SimpleNamespace(from_settings=lambda settings: rag)
            settings_module = types.ModuleType("document_rag.settings")
            settings_module.Settings = lambda: types.SimpleNamespace(DOCUMENT_RAG_VECTOR_DB_CACHE_DIR=str(cache))
            modules = {"document_rag": package, "document_rag.rag": rag_module, "document_rag.settings": settings_module}
            with patch.dict(sys.modules, modules), patch.object(sys, "argv", ["chatbot.py", str(pdf)]), patch("builtins.input", return_value="exit"), patch("sys.stdout", new_callable=io.StringIO):
                runpy.run_path(str(SCRIPT), run_name="__main__")
            self.assertEqual(calls, [{"paths": [str(pdf)], "verbose": True}])
