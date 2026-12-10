#!/bin/sh
set -eu
cd "$(dirname "$0")"
FL_RUNTIME="${FL_PYTHON:-python3}"
if [ -z "${FL_PYTHON:-}" ] && [ -f .python-path ]; then
    FL_RUNTIME="$(cat .python-path)"
elif [ -z "${FL_PYTHON:-}" ] && [ -x .venv/bin/python ]; then
    FL_RUNTIME=".venv/bin/python"
fi
"$FL_RUNTIME" terminal_demo.py "$@"
if [ "$#" -eq 0 ]; then
    printf '\n演示结束。截图保存到 docs/figures 后，再将图片插入报告或运行文档生成脚本。\n按回车关闭。'
    read FL_FINISH
fi
