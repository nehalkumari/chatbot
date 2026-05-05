"use client";
import ChatWindow from "@/components/ChatWindow";
import ChatInput from "@/components/ChatInput";
import { useChat } from "@/hooks/useChat";

export default function Home() {
  const { messages, suggestions, isLoading, error, send, reset, hasRestoredHistory } = useChat();

  return (
    <main className="chat-page">
      <header className="chat-header">
        <h1>CareerBot</h1>
        <button onClick={reset} className="new-chat-btn">
          New Chat
        </button>
      </header>

      {error && (
        <div style={{ color: "#f87171", padding: "10px 20px" }}>
          {error}
        </div>
      )}

      {hasRestoredHistory && (
        <div style={{
          textAlign: "center",
          fontSize: "0.75rem",
          color: "#9ca3af",
          padding: "6px 0 2px",
          letterSpacing: "0.01em",
        }}>
          Continuing previous conversation •{" "}
          <button
            onClick={reset}
            style={{
              background: "none",
              border: "none",
              color: "#6366f1",
              cursor: "pointer",
              fontSize: "inherit",
              padding: 0,
              textDecoration: "underline",
            }}
          >
            Start fresh
          </button>
        </div>
      )}

      <ChatWindow messages={messages} isLoading={isLoading} />
      
      <ChatInput onSend={send} isLoading={isLoading} suggestions={suggestions} />
    </main>
  );
}
