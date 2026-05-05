"use client";
export default function TypingIndicator() {
  return (
    <div className="msg-row-bot">
      <div className="bot-avatar">🤖</div>
      <div className="msg-bot">
        <div className="loading-dots">
          <span></span>
          <span></span>
          <span></span>
        </div>
      </div>
    </div>
  );
}
