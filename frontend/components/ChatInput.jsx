"use client";
import { useState, useRef, useCallback } from "react";

export default function ChatInput({ onSend, isLoading, suggestions = [] }) {
  const [value, setValue] = useState("");
  const textareaRef = useRef(null);

  const handleSend = useCallback(() => {
    const msg = value.trim();
    if (!msg || isLoading) return;
    onSend(msg);
    setValue("");
  }, [value, isLoading, onSend]);

  const handleKeyDown = (e) => {
    if (e.key === "Enter" && !e.shiftKey) {
      e.preventDefault();
      handleSend();
    }
  };

  return (
    <>
      {suggestions && suggestions.length > 0 && (
        <div className="chips-row hide-scrollbar" style={{ overflowX: "auto", flexWrap: "nowrap" }}>
          {suggestions.map((hint) => (
            <button
              key={hint}
              onClick={() => { setValue(hint); textareaRef.current?.focus(); }}
              className="chip"
              style={{ whiteSpace: "nowrap" }}
            >
              {hint}
            </button>
          ))}
        </div>
      )}

      <div className="chat-input-area">
        <div className="input-row">
          <textarea
            ref={textareaRef}
            value={value}
            onChange={(e) => setValue(e.target.value)}
            onKeyDown={handleKeyDown}
            disabled={isLoading}
            placeholder="Message CareerBot..."
            className="chat-input hide-scrollbar"
            rows={1}
          />
          <button
            onClick={handleSend}
            disabled={!value.trim() || isLoading}
            className="send-btn"
          >
            Send
          </button>
        </div>
      </div>
    </>
  );
}
