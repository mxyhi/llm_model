import React, { useMemo, useRef, useState } from "react";
import { streamChatCompletion, type ChatMessage } from "./api";

type UiMessage = ChatMessage & {
  id: string;
};

function nowId(): string {
  return `${Date.now()}-${Math.random().toString(16).slice(2)}`;
}

export function App(): React.ReactElement {
  const [messages, setMessages] = useState<UiMessage[]>(() => [
    {
      id: nowId(),
      role: "assistant",
      content:
        "我是 miniLLM（迷你GPT）。我很小，但能帮你把“训练→部署→使用”的闭环跑通。你可以问我前端问题试试。",
    },
  ]);
  const [input, setInput] = useState<string>("");
  const [isStreaming, setIsStreaming] = useState<boolean>(false);
  const abortRef = useRef<AbortController | null>(null);

  const apiMessages = useMemo<ChatMessage[]>(
    () => messages.map(({ role, content }) => ({ role, content })),
    [messages],
  );

  async function onSend(): Promise<void> {
    const trimmed = input.trim();
    if (!trimmed || isStreaming) return;

    const user: UiMessage = { id: nowId(), role: "user", content: trimmed };
    const assistant: UiMessage = { id: nowId(), role: "assistant", content: "" };

    setMessages((prev) => [...prev, user, assistant]);
    setInput("");
    setIsStreaming(true);

    const controller = new AbortController();
    abortRef.current = controller;

    try {
      for await (const delta of streamChatCompletion(
        {
          messages: [...apiMessages, { role: "user", content: trimmed }],
          max_tokens: 256,
          temperature: 0.8,
          top_k: 40,
          seed: 42,
        },
        controller.signal,
      )) {
        setMessages((prev) =>
          prev.map((m) => (m.id === assistant.id ? { ...m, content: m.content + delta } : m)),
        );
      }
    } finally {
      setIsStreaming(false);
      abortRef.current = null;
    }
  }

  function onStop(): void {
    abortRef.current?.abort();
  }

  return (
    <div className="page">
      <header className="header">
        <div className="title">miniLLM Chat</div>
        <div className="subtitle">从零训练迷你 GPT → FastAPI 流式 → Web UI</div>
      </header>

      <main className="chat">
        {messages.map((m) => (
          <div key={m.id} className={`msg ${m.role}`}>
            <div className="role">{m.role}</div>
            <div className="bubble">{m.content || (m.role === "assistant" && isStreaming ? "…" : "")}</div>
          </div>
        ))}
      </main>

      <footer className="composer">
        <textarea
          className="input"
          placeholder="输入问题（Enter 发送，Shift+Enter 换行）"
          value={input}
          onChange={(e) => setInput(e.target.value)}
          onKeyDown={(e) => {
        // 忽略 IME 输入法组合状态下的 Enter 键（如拼音输入确认）
        if (e.key === "Enter" && !e.shiftKey && !e.nativeEvent.isComposing) {
              e.preventDefault();
              void onSend();
            }
          }}
          disabled={isStreaming}
        />
        <div className="actions">
          <button className="btn" onClick={() => void onSend()} disabled={isStreaming || !input.trim()}>
            发送
          </button>
          <button className="btn secondary" onClick={onStop} disabled={!isStreaming}>
            停止
          </button>
        </div>
      </footer>
    </div>
  );
}
