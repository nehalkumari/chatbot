"use client";
/**
 * useChat.js
 * ----------
 * Custom hook that manages the entire chat state:
 *   - messages array
 *   - suggestions (dynamic quick-reply chips from the API)
 *   - session ID (persisted in sessionStorage)
 *   - loading / error states
 *   - send message action
 *
 * localStorage persistence:
 *   "careerbot_messages"  → full UI messages array (text bubbles + course cards)
 *   "careerbot_history"   → conversationHistory array (role/content pairs sent to AI)
 */

import { useState, useCallback, useEffect, useRef } from "react";
import { v4 as uuidv4 } from "uuid";
import { sendMessage } from "@/services/api";

/**
 * @typedef {Object} Message
 * @property {string} id        - Unique message ID
 * @property {"user"|"bot"} role
 * @property {string} text      - Message text
 * @property {Array}  courses   - Course recommendations (bot messages only)
 * @property {number} timestamp - Unix ms
 */

const WELCOME_MSG = {
  id: "welcome",
  role: "bot",
  text: "👋 Hi! I'm your AI Career Advisor. Tell me what skills you know and what you want to learn — I'll recommend the perfect courses for your journey!",
  courses: [],
  timestamp: Date.now(),
};

const DEFAULT_SUGGESTIONS = [
  "I know Python",
  "I want to learn Machine Learning",
  "I'm a complete beginner",
];

// Declared once outside the hook so it survives re-renders
let conversationHistory = [];

// ── localStorage helpers ───────────────────────────────────────────────────

/**
 * Persist messages, conversationHistory, and sessionContext to localStorage.
 * Falls back to trimming the last 20 items if storage is full (quota exceeded).
 * @param {Array}  msgs    - UI messages array
 * @param {Array}  history - AI conversation history array
 * @param {Object|null} context - SessionContext from the backend profile
 */
function saveToStorage(msgs, history, context = null) {
  try {
    localStorage.setItem("careerbot_messages", JSON.stringify(msgs));
    localStorage.setItem("careerbot_history",  JSON.stringify(history));
    if (context) {
      localStorage.setItem("careerbot_context", JSON.stringify(context));
    }
  } catch (e) {
    // Storage quota exceeded — keep only the most recent 20 entries
    try {
      const trimmedMessages = msgs.slice(-20);
      const trimmedHistory  = history.slice(-20);
      localStorage.setItem("careerbot_messages", JSON.stringify(trimmedMessages));
      localStorage.setItem("careerbot_history",  JSON.stringify(trimmedHistory));
      if (context) {
        localStorage.setItem("careerbot_context", JSON.stringify(context));
      }
    } catch (_) {
      // If it still fails, silently give up — chat still works, just won't persist
    }
  }
}

/** Remove all three localStorage keys (called on New Chat). */
function clearStorage() {
  localStorage.removeItem("careerbot_messages");
  localStorage.removeItem("careerbot_history");
  localStorage.removeItem("careerbot_context");
}

// ── Hook ───────────────────────────────────────────────────────────────────

export function useChat() {
  const [messages, setMessages] = useState([]);
  const [suggestions, setSuggestions] = useState(DEFAULT_SUGGESTIONS);
  const [isLoading, setIsLoading] = useState(false);
  const [error, setError] = useState(null);
  // True when the app loaded with saved history rather than a fresh session
  const [hasRestoredHistory, setHasRestoredHistory] = useState(false);
  const sessionIdRef = useRef(null);

  // ── Initialize session & restore localStorage on mount ──────────────────
  useEffect(() => {
    // Session ID (tab-scoped; keep using sessionStorage for this)
    const stored = sessionStorage.getItem("career_bot_session");
    if (stored) {
      sessionIdRef.current = stored;
    } else {
      const id = uuidv4();
      sessionIdRef.current = id;
      sessionStorage.setItem("career_bot_session", id);
    }

    // Attempt to restore persisted conversation
    try {
      const savedMessages = localStorage.getItem("careerbot_messages");
      const savedHistory  = localStorage.getItem("careerbot_history");
      // Note: careerbot_context is managed server-side; we just restore it
      // so it can be shown in debug/profile — the backend reconstructs it
      // authoritatively from client_history on every request.

      if (savedMessages) {
        const parsed = JSON.parse(savedMessages);
        if (Array.isArray(parsed) && parsed.length > 0) {
          setMessages(parsed);
          setHasRestoredHistory(true);
        } else {
          setMessages([{ ...WELCOME_MSG, id: uuidv4(), timestamp: Date.now() }]);
        }
      } else {
        setMessages([{ ...WELCOME_MSG, id: uuidv4(), timestamp: Date.now() }]);
      }

      if (savedHistory) {
        const parsedHistory = JSON.parse(savedHistory);
        if (Array.isArray(parsedHistory)) {
          conversationHistory = parsedHistory;
        }
      }
    } catch (e) {
      // Corrupted data — wipe it and start fresh
      clearStorage();
      conversationHistory = [];
      setMessages([{ ...WELCOME_MSG, id: uuidv4(), timestamp: Date.now() }]);
    }
  }, []);

  // ── Persist messages to localStorage whenever they change ────────────────
  useEffect(() => {
    if (messages.length > 0) {
      saveToStorage(messages, conversationHistory);
    }
  }, [messages]);

  // ── Send a message ────────────────────────────────────────────────────────
  const send = useCallback(async (text) => {
    if (!text.trim() || isLoading) return;

    const userMsg = {
      id: uuidv4(),
      role: "user",
      text: text.trim(),
      courses: [],
      timestamp: Date.now(),
    };

    // Optimistically append user message
    setMessages((prev) => [...prev, userMsg]);
    setIsLoading(true);
    setError(null);

    // ADD user message to history first
    conversationHistory.push({ role: "user", content: text.trim() });

    try {
      // SEND full history to AI every time
      const data = await sendMessage(sessionIdRef.current, text.trim(), conversationHistory);

      const botMsg = {
        id: uuidv4(),
        role: "bot",
        text: data.reply,
        courses: data.courses || [],
        intent: data.intent,
        timestamp: Date.now(),
      };

      setMessages((prev) => {
        const updated = [...prev, botMsg];
        // Sync conversationHistory and sessionContext save together with the new messages snapshot
        const context = data.profile?.context ?? null;
        saveToStorage(updated, conversationHistory, context);
        return updated;
      });

      // ADD bot reply to history
      conversationHistory.push({ role: "assistant", content: data.reply });

      // ── Update dynamic suggestions from API ─────────────────────────────
      if (data.suggestions && data.suggestions.length > 0) {
        setSuggestions(data.suggestions);
      }
    } catch (err) {
      setError(err.message);
      const errMsg = {
        id: uuidv4(),
        role: "bot",
        text: "⚠️ Sorry, I couldn't connect to the server. Please make sure the backend is running.",
        courses: [],
        timestamp: Date.now(),
      };
      setMessages((prev) => {
        const updated = [...prev, errMsg];
        saveToStorage(updated, conversationHistory);
        return updated;
      });
    } finally {
      setIsLoading(false);
    }
  }, [isLoading]);

  // ── Clear / reset conversation ────────────────────────────────────────────
  const reset = useCallback(() => {
    // Clear localStorage first
    clearStorage();

    // Reset in-memory history
    conversationHistory = [];

    // Generate a fresh session
    const id = uuidv4();
    sessionIdRef.current = id;
    sessionStorage.setItem("career_bot_session", id);

    // Reset all state
    setMessages([{ ...WELCOME_MSG, id: uuidv4(), timestamp: Date.now() }]);
    setSuggestions(DEFAULT_SUGGESTIONS);
    setError(null);
    setHasRestoredHistory(false);
  }, []);

  return { messages, suggestions, isLoading, error, send, reset, hasRestoredHistory };
}
