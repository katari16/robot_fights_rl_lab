"""Build mjswan's browser library using the separate simulation environment."""

import os
import subprocess
from mjswan.build.frontend import ClientBuilder, TEMPLATE_DIR

builder = ClientBuilder(TEMPLATE_DIR)
builder.create_env()
env = os.environ.copy()
env["PATH"] = str(builder.nodeenv_dir / "bin") + os.pathsep + env.get("PATH", "")
npm = str(builder.nodeenv_dir / "bin/npm")
subprocess.run([npm, "ci"], cwd=TEMPLATE_DIR, env=env, check=True)
subprocess.run([npm, "run", "build"], cwd=TEMPLATE_DIR, env=env, check=True)
