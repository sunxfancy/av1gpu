"""Expand the core and development portions of AMD's Windows SDK wheels for CI."""
import os
from pathlib import Path
import shutil
import sys
import sysconfig
import tarfile

site = Path(sysconfig.get_path("purelib"))
root = Path(sys.argv[1]).resolve()
root.mkdir(parents=True, exist_ok=True)
core = (site / "_rocm_sdk_core").resolve()
archive, = (site / "rocm_sdk_devel").glob("_devel.tar*")
with tarfile.open(archive) as sdk:
    for entry in sdk:
        relative = Path(entry.name).relative_to("_rocm_sdk_devel")
        dest = (root / relative).resolve()
        if not dest.is_relative_to(root):
            raise ValueError(entry.name)
        if entry.isdir():
            dest.mkdir(parents=True, exist_ok=True)
        elif entry.isfile():
            dest.parent.mkdir(parents=True, exist_ok=True)
            with sdk.extractfile(entry) as src, dest.open("wb") as out:
                shutil.copyfileobj(src, out)
        elif entry.issym():
            # Links to math-library wheels are optional for the encoder.
            target = (site / entry.name).parent.joinpath(entry.linkname).resolve()
            if target.is_relative_to(core):
                dest.parent.mkdir(parents=True, exist_ok=True)
                # The Python installation and RUNNER_TEMP can be on different drives.
                if target.drive == dest.drive:
                    os.link(target, dest)
                else:
                    shutil.copyfile(target, dest)
