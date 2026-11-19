"""Test imports without starting ComfyUI; all media files use temporary directories."""

from pathlib import Path
import sys
import tempfile
import types
import unittest
from unittest.mock import patch

sys.path.insert(0, str(Path(__file__).parents[3]))
import comfy.cli_args
comfy.cli_args.args.cpu = True
import folder_paths

package = types.ModuleType("mnodes_test")
package.__path__ = [str(Path(__file__).parents[1])]
sys.modules[package.__name__] = package

from mnodes_test.media.cache import get_cache


class MediaTestCase(unittest.TestCase):
    def setUp(self):
        temporary = tempfile.TemporaryDirectory()
        self.addCleanup(temporary.cleanup)
        self.root = Path(temporary.name)
        for name in ("input", "output"):
            directory = self.root / name
            directory.mkdir()
            item = patch.object(folder_paths, "get_" + name + "_directory", return_value=str(directory))
            item.start()
            self.addCleanup(item.stop)
        get_cache.cache_clear()
        self.addCleanup(get_cache.cache_clear)
