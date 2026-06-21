import ast
import importlib.util
import os
import subprocess
import sys

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


def _load_launch():
    spec = importlib.util.spec_from_file_location(
        "launch_study", os.path.join(ROOT, "infra", "launch_study.py"))
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def _local_imports(path, root):
    with open(path, encoding="utf-8") as f:
        tree = ast.parse(f.read())
    names = set()
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            for n in node.names:
                names.add(n.name.split(".")[0])
        elif isinstance(node, ast.ImportFrom) and node.module and node.level == 0:
            names.add(node.module.split(".")[0])
    return {n for n in names if os.path.exists(os.path.join(root, n + ".py"))}


def test_prefix_and_modules_exist():
    mod = _load_launch()
    assert mod.PREFIX == "memristive-crossbar"
    assert "coupled_ablation.py" in mod.MODULES
    for m in mod.MODULES:
        assert os.path.exists(os.path.join(ROOT, m)), f"missing runtime module {m}"


def test_modules_cover_import_closure():
    mod = _load_launch()
    have = {m[:-3] for m in mod.MODULES}                 # strip .py
    seen, frontier = set(), {"coupled_ablation"}
    while frontier:
        cur = frontier.pop()
        if cur in seen:
            continue
        seen.add(cur)
        frontier |= _local_imports(os.path.join(ROOT, cur + ".py"), ROOT)
    assert seen <= have, f"MODULES missing import-closure members: {seen - have}"


def test_dry_run_makes_no_aws_call():
    res = subprocess.run(
        [sys.executable, os.path.join(ROOT, "infra", "launch_study.py"), "--dry-run"],
        capture_output=True, text=True)
    assert res.returncode == 0
    assert "DRY RUN" in res.stdout


def test_userdata_runs_study_and_self_terminates():
    with open(os.path.join(ROOT, "infra", "userdata.sh"), encoding="utf-8") as f:
        ud = f.read()
    assert "pip3 install numpy scipy" in ud            # ceilings (via manhattan) needs scipy
    assert "OMP_NUM_THREADS" in ud
    assert "coupled_ablation.py --nproc" in ud
    # Must use `nproc --all`, not bare `nproc`: GNU nproc honors OMP_NUM_THREADS=1 (set above for BLAS),
    # so bare `nproc` returns 1 and the sweep runs serially past the watchdog. Regression guard.
    assert "nproc --all" in ud
    assert "coupled_ablation_parity3.json" in ud
    assert "shutdown -h now" in ud                     # self-terminate
    assert "sleep 3600" in ud                          # watchdog
