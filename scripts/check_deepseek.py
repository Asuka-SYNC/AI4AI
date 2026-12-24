#!/usr/bin/env python
"""One short DeepSeek slow-planner call; verifies JSON output and key setup."""
from __future__ import annotations

import json
from pathlib import Path

from hjepa_lab.agents import DeepSeekSlow
from hjepa_lab.utils.logging import save_json


def main() -> None:
    slow = DeepSeekSlow.from_yaml()
    text = slow.act(
        "用户想要把目标字符串 HELLO 交给机械臂打字。请给出一个简短的慢系统决策。",
        context="当前只有慢系统接口被测试；不要输出关节角，不要输出额外文本。",
    )
    print(text)
    out = Path("artifacts/runs/deepseek")
    out.mkdir(parents=True, exist_ok=True)
    save_json(out / "smoke.json", {"raw": text})

if __name__ == "__main__":
    main()
