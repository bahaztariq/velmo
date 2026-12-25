"""Support for files written when Velmo was called Kerniq."""

import importlib
import importlib.abc
import importlib.machinery
import sys


class _Alias(importlib.abc.MetaPathFinder, importlib.abc.Loader):
    """Imports old.x as the very same module object as new.x, so classes aren't duplicated."""

    def __init__(self, old: str, new: str):
        self.old, self.new = old, new

    def find_spec(self, name, path=None, target=None):
        return importlib.machinery.ModuleSpec(name, self) if name.startswith(self.old + ".") else None

    def create_module(self, spec):
        module = importlib.import_module(self.new + spec.name.removeprefix(self.old))
        self._spec = module.__spec__
        return module

    def exec_module(self, module):
        module.__spec__ = self._spec  # the import system set it to the old name's


def alias(old: str, new: str) -> None:
    sys.meta_path.insert(0, _Alias(old, new))
