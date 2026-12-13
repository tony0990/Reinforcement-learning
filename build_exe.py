"""Build the Windows program: dist/ORBIT-RL.exe (one file, no Python needed on the target PC).

    python build_exe.py

The program runs every trained agent with numpy only (agents/runtime.py), so torch, stable-baselines3,
scikit-learn and the plotting stack are left out. Bundled data: the Earth textures, the configs and
models/policies (the exported weights and rule files). Rebuild after `python -m agents.export`.
"""
import shutil
import sys
from pathlib import Path

import PyInstaller.__main__

ROOT = Path(__file__).resolve().parent
SEP = ";" if sys.platform == "win32" else ":"
EXCLUDE = ["torch", "tensorflow", "keras", "stable_baselines3", "sb3_contrib", "sklearn", "scipy", "matplotlib",
           "pandas", "tensorboard", "IPython", "jupyter", "notebook", "pytest", "numba", "sympy"]


def main():
    if not (ROOT / "models/policies").exists() or not any((ROOT / "models/policies").glob("*.npz")):
        sys.exit("no exported policies: run  python -m agents.export  first")
    data = [("render/assets", "render/assets"), ("configs", "configs"), ("models/policies", "models/policies")]
    args = [str(ROOT / "app.py"), "--name", "ORBIT-RL", "--onefile", "--windowed", "--noconfirm", "--clean",
            "--paths", str(ROOT), "--paths", str(ROOT / "orbit_rl_member3_repo_branch"),
            "--hidden-import", "rewards", "--hidden-import", "rewards.reward",
            "--distpath", str(ROOT / "dist"), "--workpath", str(ROOT / "build"), "--specpath", str(ROOT / "build")]
    for src, dst in data:
        args += ["--add-data", f"{ROOT / src}{SEP}{dst}"]
    for m in EXCLUDE:
        args += ["--exclude-module", m]
    PyInstaller.__main__.run(args)
    shutil.copy(ROOT / "RUN_GUIDE.md", ROOT / "dist" / "RUN_GUIDE.md")
    print("built", ROOT / "dist" / "ORBIT-RL.exe")


if __name__ == "__main__":
    main()
