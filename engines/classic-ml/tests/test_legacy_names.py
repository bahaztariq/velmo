"""Models and scripts from before the rename (Kerniq to Velmo) must keep working."""

import io
import pickle
import subprocess
import sys

import pytest
from test_script import artifacts, run_script

from velmo_api.models import RunStatus


@pytest.mark.parametrize(("module", "name"), [("model", "KerniqModel"), ("model", "MultiTargetModel"), ("preprocess", "FeaturePipeline"),
                                              ("forecast", "ETS")])
def test_old_model_files_find_their_classes(module, name):
    # What a pickle written by Kerniq holds for a class: its old module and name. A new process, as in a worker or a script.
    code = f"import pickle, sys; c = pickle.loads(b'ckerniq_classic.{module}\\n{name}\\n.'); print(c.__module__, c.__name__)"
    out = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True, check=False)
    assert out.stdout.split() == [f"velmo_classic.{module}", name.replace("Kerniq", "Velmo")], out.stderr


def test_old_and_new_names_are_the_same_class():
    from velmo_classic.model import VelmoModel

    assert pickle.load(io.BytesIO(b"ckerniq_classic.model\nKerniqModel\n.")) is VelmoModel


def test_scripts_written_for_kerniq_still_run(project):
    code = """
import os, kerniq
kerniq.log_metric("score", 0.5)
kerniq.output_path("a.txt").write_text(os.environ["KERNIQ_OUTPUT_DIR"])
"""
    exp = run_script(project, code)
    assert exp.status == RunStatus.completed, exp.error
    assert "a.txt" in artifacts(exp.id) and exp.metrics["last_score"] == 0.5
