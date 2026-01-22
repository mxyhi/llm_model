from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import cast
from typing import Iterable

from .types import ChatExample, ChatMessage, Role


def _parse_role(obj: object) -> Role:
    if obj in ("system", "user", "assistant"):
        return cast(Role, obj)
    raise ValueError(f"invalid role: {obj!r}")


def _parse_message(obj: object) -> ChatMessage:
    if not isinstance(obj, dict):
        raise ValueError(f"message must be object, got: {type(obj).__name__}")
    role_obj = obj.get("role")
    content_obj = obj.get("content")
    role = _parse_role(role_obj)
    if not isinstance(content_obj, str):
        raise ValueError("message.content must be string")
    return ChatMessage(role=role, content=content_obj)


def _parse_example(obj: object) -> ChatExample:
    if not isinstance(obj, dict):
        raise ValueError("each line must be a JSON object")
    messages_obj = obj.get("messages")
    if not isinstance(messages_obj, list):
        raise ValueError("example.messages must be a list")
    messages = tuple(_parse_message(m) for m in messages_obj)
    if len(messages) == 0:
        raise ValueError("example.messages must not be empty")
    return ChatExample(messages=messages)


def read_jsonl(path: str | Path) -> list[ChatExample]:
    p = Path(path)
    if not p.exists():
        raise FileNotFoundError(str(p))

    examples: list[ChatExample] = []
    with p.open("r", encoding="utf-8") as f:
        for line_no, line in enumerate(f, start=1):
            raw = line.strip()
            if not raw:
                continue
            try:
                obj = json.loads(raw)
                examples.append(_parse_example(obj))
            except Exception as e:  # noqa: BLE001 - 教学代码：保留上下文
                raise ValueError(f"invalid jsonl at line {line_no}: {e}") from e
    return examples


def write_jsonl(path: str | Path, examples: Iterable[ChatExample]) -> None:
    p = Path(path)
    p.parent.mkdir(parents=True, exist_ok=True)
    with p.open("w", encoding="utf-8") as f:
        for ex in examples:
            obj = {
                "messages": [{"role": m.role, "content": m.content} for m in ex.messages],
            }
            f.write(json.dumps(obj, ensure_ascii=False) + "\n")


def make_sample_dataset() -> list[ChatExample]:
    """
    一个“能跑通训练”的最小样例数据集（中文 + Web 前端主题）。
    训练质量不追求强，只追求：
    - loss 能下降
    - 生成文本开始“更像”训练语料
    """
    system = ChatMessage(
        role="system",
        content="你是一个耐心的前端助教，用简短步骤回答问题。",
    )
    pairs: list[tuple[str, str]] = [
        ("什么是 DOM？", "DOM 是浏览器把 HTML 解析成的树形结构，你可以用 JS 读取和修改它。"),
        ("解释一下事件冒泡。", "事件从目标元素向上层父元素传播的过程；可用 e.stopPropagation() 阻止。"),
        ("什么是事件委托？", "把监听器绑在父元素上，通过 event.target 判断来源，减少监听数量。"),
        ("CSS 选择器优先级怎么计算？", "一般是：!important > 行内 > id > class/属性/伪类 > 标签/伪元素 > 通配符。"),
        ("解释一下 BFC。", "块级格式化上下文；能避免外边距折叠、包含浮动、隔离布局。"),
        ("如何让元素水平垂直居中？", "常用：display:flex + justify-content/align-items:center。"),
        ("Promise 和 async/await 的关系？", "async/await 是 Promise 的语法糖，让异步代码写起来更像同步。"),
        ("怎么处理并发请求数量？", "实现一个并发池：队列 + 计数器，达到上限就等待前一个完成。"),
        ("React 里 key 有什么用？", "帮助 React 在 diff 时识别列表项，减少错误复用和重渲染。"),
        ("React 里 useEffect 什么时候执行？", "渲染后执行；依赖数组变化会触发；返回函数用于清理。"),
        ("什么是闭包？", "函数可以记住并访问它定义时的作用域变量，即使在外层函数结束后。"),
        ("解释一下 CORS。", "浏览器的跨域访问限制；服务端通过响应头允许指定来源/方法/头。"),
    ]

    examples: list[ChatExample] = []
    for q, a in pairs:
        examples.append(
            ChatExample(
                messages=(
                    system,
                    ChatMessage(role="user", content=q),
                    ChatMessage(role="assistant", content=a),
                )
            )
        )
    return examples


def _main() -> None:
    parser = argparse.ArgumentParser(description="Generate a minimal JSONL chat dataset.")
    parser.add_argument("--out", type=str, default="data/sample.jsonl", help="Output JSONL path")
    args = parser.parse_args()

    out_path = Path(args.out)
    write_jsonl(out_path, make_sample_dataset())
    print(f"Wrote sample dataset: {out_path} ({len(make_sample_dataset())} examples)")


if __name__ == "__main__":
    _main()
