"""准备并校验选题一的四份课程数据，默认写入项目的 data 目录。"""

import argparse
import hashlib
import os
from pathlib import Path
import shutil
import subprocess
import tempfile
from urllib.request import urlopen


ROOT = Path(__file__).resolve().parent
REVISION = "138ac9eb11b474c67b2e3ce8a4121e29c4dfb9e8"
BASE_URL = (
    f"https://raw.githubusercontent.com/getm0ss1moving/network-homework/{REVISION}"
)
SHA256 = {
    "client1_data.pt": "36e768b59282c6b1e886b5d202fa9d70f503e7eaf5b6c79c0a23ce78723cf61d",
    "client2_data.pt": "8db40e581d6435d42520f32b3ada460f59cf971432ce15ffc6c1af0a16d54eee",
    "client3_data.pt": "1201067bdfaa5df75c475ed7ae0103a02f030fd51779c068824a499a242e80d5",
    "test_data.pt": "d70adec0a171ccc123f029aa040250f41800e50bae7a7ab115a385cc73d81a83",
}


def verify(path):
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    if digest.hexdigest() != SHA256[path.name]:
        raise ValueError(f"{path.name} 的 SHA-256 与课程原件不符，未覆盖已有文件")


def fetch(path, source, offline):
    if source is not None and (source / path.name).is_file():
        shutil.copyfile(source / path.name, path)
        return "本地目录"
    if (ROOT / ".git").exists() and shutil.which("git"):
        with path.open("wb") as stream:
            git = subprocess.run(
                ["git", "cat-file", "blob", f"{REVISION}:{path.name}"],
                cwd=ROOT,
                stdout=stream,
                stderr=subprocess.DEVNULL,
                env={**os.environ, "GIT_NO_LAZY_FETCH": "1", "GIT_ALLOW_PROTOCOL": ""},
            )
        if git.returncode == 0:
            return "本地 Git"
    if offline:
        raise FileNotFoundError(f"离线缺少 {path.name}，请用 --source 指定课程数据目录")
    with (
        urlopen(f"{BASE_URL}/{path.name}", timeout=90) as response,
        path.open("wb") as stream,
    ):
        shutil.copyfileobj(response, stream)
    return "GitHub"


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", type=Path, help="优先从这个目录复制课程原件")
    parser.add_argument("--data-dir", type=Path, default=ROOT / "data", help="目标目录")
    parser.add_argument(
        "--offline", action="store_true", help="只用本地文件或 Git 对象"
    )
    parser.add_argument("--check", action="store_true", help="仅校验，不下载或写入")
    args = parser.parse_args()
    if args.source is not None and not args.source.is_dir():
        parser.error(f"找不到数据目录 {args.source}")
    try:
        for name in SHA256:
            dest = args.data_dir / name
            origin = "已有文件"
            if dest.exists() or dest.is_symlink() or args.check:
                verify(dest)
            else:
                dest.parent.mkdir(parents=True, exist_ok=True)
                with tempfile.TemporaryDirectory(dir=dest.parent) as temp:
                    candidate = Path(temp) / name
                    origin = fetch(candidate, args.source, args.offline)
                    verify(candidate)
                    # 只发布校验成功的完整文件。若同名文件在准备期间出现，拒绝覆盖。
                    os.link(candidate, dest)
            print(f"[已校验] {name} ({origin})", flush=True)
    except (OSError, ValueError) as error:
        parser.exit(1, f"数据准备失败，{error}\n")


if __name__ == "__main__":
    main()
