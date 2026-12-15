"""保留 Isaac Gym 项目原来的看板启动入口。"""

from pathlib import Path
import runpy


if __name__ == "__main__":
    project = Path(__file__).resolve().parents[2]
    entry = project.parent / "training-dashboard" / "training_dashboard.py"
    runpy.run_path(str(entry))["main"](default_logdir=project / "logs")
