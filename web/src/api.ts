export type Role = "system" | "user" | "assistant";

export type ChatMessage = {
  role: Role;
  content: string;
};

export type ChatCompletionsRequest = {
  messages: ChatMessage[];
  stream?: boolean;
  max_tokens?: number;
  temperature?: number;
  top_k?: number | null;
  seed?: number;
};

const API_BASE =
  (import.meta.env.VITE_API_BASE as string | undefined) ?? "http://127.0.0.1:8000";

function isObject(value: unknown): value is Record<string, unknown> {
  return typeof value === "object" && value !== null;
}

function parseDeltaEvent(data: string): string | null {
  if (data === "[DONE]") return null;
  const parsed: unknown = JSON.parse(data);
  if (!isObject(parsed)) throw new Error("SSE data is not an object");
  const delta = parsed["delta"];
  if (typeof delta !== "string") throw new Error("SSE delta is not a string");
  return delta;
}

/**
 * 解析 FastAPI 返回的 SSE 文本流。
 * 事件格式：
 *   data: {"delta":"..."}
 *   \n
 *   data: [DONE]
 */
export async function* streamChatCompletion(
  req: ChatCompletionsRequest,
  signal?: AbortSignal,
): AsyncGenerator<string> {
  const init: RequestInit = {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify({ ...req, stream: true }),
  };
  if (signal) init.signal = signal;

  const res = await fetch(`${API_BASE}/v1/chat/completions`, init);
  if (!res.ok) {
    const text = await res.text();
    throw new Error(`HTTP ${res.status}: ${text}`);
  }
  if (!res.body) throw new Error("Response body is empty");

  const reader = res.body.getReader();
  const decoder = new TextDecoder("utf-8");
  let buffer = "";

  while (true) {
    const { value, done } = await reader.read();
    if (done) break;
    buffer += decoder.decode(value, { stream: true });

    // SSE event 用空行分隔
    // 这里做一个简单解析：按 "\n\n" 切块
    while (true) {
      const sepIndex = buffer.indexOf("\n\n");
      if (sepIndex === -1) break;

      const rawEvent = buffer.slice(0, sepIndex);
      buffer = buffer.slice(sepIndex + 2);

      const lines = rawEvent.split("\n");
      for (const line of lines) {
        if (!line.startsWith("data:")) continue;
        const data = line.slice("data:".length).trim();
        if (!data) continue;
        const delta = parseDeltaEvent(data);
        if (delta === null) return;
        yield delta;
      }
    }
  }
}
