import os
from pathlib import Path
import shutil

from setuptools import find_packages, setup

try:
    from distutils.command.install_data import install_data
except ImportError:
    from setuptools._distutils.command.install_data import install_data

try:
    from colcon_core.distutils.commands.symlink_data import symlink_data
except ImportError:
    symlink_data = None

package_name = "maker_l01_controller"


class SyncInstalledModsMixin:
    """Replace installed Mod directories instead of merging stale contents."""

    def run(self):
        self._reset_installed_mods()
        super().run()

    def _reset_installed_mods(self):
        source_root = Path(__file__).resolve().parent / "mods"
        installed_root = Path(self.install_dir) / "share" / package_name / "mods"

        # A symlinked root already follows the source tree and must never be
        # traversed for deletion: doing so could remove source files.
        if installed_root.is_symlink() or not installed_root.is_dir():
            return

        source_mods = (
            {
                child.name
                for child in source_root.iterdir()
                if child.is_dir() and (child / "mod.yaml").is_file()
            }
            if source_root.is_dir()
            else set()
        )

        for installed_mod in installed_root.iterdir():
            # Only direct children that contain a Mod manifest are eligible.
            # A broken manifest link is expected after deleting a Mod built
            # with --symlink-install.
            manifest = installed_mod / "mod.yaml"
            if installed_mod.is_symlink():
                installed_mod.unlink()
            elif installed_mod.is_dir() and (
                manifest.is_file() or manifest.is_symlink()
            ):
                shutil.rmtree(installed_mod)
            else:
                continue

            self.announce(
                (
                    "refreshing installed Mod: "
                    if installed_mod.name in source_mods
                    else "removing stale built-in Mod: "
                )
                + str(installed_mod),
                level=2,
            )


class SyncModInstallData(SyncInstalledModsMixin, install_data):
    """Install Mod-local relative symlinks without expanding large binaries."""

    def copy_file(self, src, dst, *args, **kwargs):
        if not os.path.islink(src):
            return super().copy_file(src, dst, *args, **kwargs)

        target = (
            os.path.join(dst, os.path.basename(src))
            if os.path.isdir(dst)
            else dst
        )
        os.makedirs(os.path.dirname(target), exist_ok=True)
        if os.path.lexists(target):
            os.remove(target)
        os.symlink(os.readlink(src), target)
        return target, True


if symlink_data is not None:

    class SyncModSymlinkData(SyncInstalledModsMixin, symlink_data):
        def copy_file(self, src, dst, **kwargs):
            if kwargs.get("link"):
                return super().copy_file(src, dst, **kwargs)

            if os.path.islink(dst) and os.path.isdir(dst):
                # The install directory already follows the source tree.
                # Never unlink a child through it, since that would delete
                # the source file rather than an installation artifact.
                return os.path.join(dst, os.path.basename(src)), False

            target = (
                os.path.join(dst, os.path.basename(src))
                if os.path.isdir(dst)
                else dst
            )
            if os.path.lexists(target):
                os.remove(target)

            # colcon-core's symlink_data checks whether the destination
            # directory exists, then unconditionally removes the new target.
            # Temporarily disabling its force branch avoids ENOENT for files
            # newly added to an existing data directory.
            original_force = self.force
            self.force = False
            try:
                return super().copy_file(src, dst, **kwargs)
            finally:
                self.force = original_force


command_classes = {"install_data": SyncModInstallData}
if symlink_data is not None:
    command_classes["symlink_data"] = SyncModSymlinkData


def get_launch_files():
    data_files = []
    source_dir = "launch"
    target_dir = os.path.join("share", package_name, "launch")

    # Preserve the source directory structure in the installed package.
    for root, dirs, files in os.walk(source_dir):
        dirs[:] = [directory for directory in dirs if directory != "__pycache__"]
        for file in files:
            if file.endswith((".pyc", ".pyo")):
                continue
            file_path = os.path.join(root, file)
            relative_path = os.path.relpath(root, source_dir)
            install_dir = os.path.join(target_dir, relative_path)
            data_files.append((install_dir, [file_path]))

    return data_files


def get_config_files():
    data_files = []
    source_dir = "config"
    target_dir = os.path.join("share", package_name, "config")

    for root, dirs, files in os.walk(source_dir):
        for file in files:
            file_path = os.path.join(root, file)
            relative_path = os.path.relpath(root, source_dir)
            install_dir = (
                target_dir
                if relative_path == "."
                else os.path.join(target_dir, relative_path)
            )
            data_files.append((install_dir, [file_path]))

    return data_files


def get_mod_files():
    data_files = []
    source_dir = "mods"
    target_dir = os.path.join("share", package_name, "mods")

    for root, dirs, files in os.walk(source_dir):
        dirs[:] = [directory for directory in dirs if directory != "__pycache__"]
        for file in files:
            if file.endswith((".pyc", ".pyo")):
                continue
            file_path = os.path.join(root, file)
            # colcon --symlink-install can leave broken data-file symlinks in
            # the build staging tree after a Mod file is moved or deleted.
            # Never turn those stale entries back into install data.
            if not os.path.isfile(file_path):
                continue
            relative_path = os.path.relpath(root, source_dir)
            install_dir = (
                target_dir
                if relative_path == "."
                else os.path.join(target_dir, relative_path)
            )
            data_files.append((install_dir, [file_path]))

    return data_files


setup(
    name=package_name,
    version="0.0.0",
    packages=find_packages(),
    data_files=[
        ("share/ament_index/resource_index/packages", ["resource/" + package_name]),
        (
            "share/" + package_name,
            ["package.xml"],
        )
    ]
    + get_launch_files()
    + get_config_files()
    + get_mod_files(),
    install_requires=["setuptools"],
    zip_safe=True,
    maintainer="liufq",
    maintainer_email="popsay@163.com",
    description="L01 state-machine controller for the maker_l01 ROS 2 backend",
    license="Apache-2.0",
    cmdclass=command_classes,
    entry_points={
        "console_scripts": [
            "control_node = maker_l01_controller.control_node:main",
        ],
    },
)
