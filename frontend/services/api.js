/**
 * api.js
 * -------
 * Thin wrapper around the FastAPI backend.
 * All fetch calls live here — components never call fetch() directly.
 */

const API_URL = process.env.NEXT_PUBLIC_API_URL || "http://localhost:8000";

/**
 * Send a chat message and receive a bot reply + course recommendations.
 * @param {string} sessionId  - UUID identifying the conversation
 * @param {string} message    - User's message text
 * @returns {Promise<{reply, intent, courses, profile, session_id}>}
 */
export async function sendMessage(sessionId, message, messagesArray = []) {
  const res = await fetch(`${API_URL}/chat`, {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify({ session_id: sessionId, message, messages: messagesArray }),
  });

  if (!res.ok) {
    const err = await res.json().catch(() => ({}));
    throw new Error(err.detail || `Server error: ${res.status}`);
  }

  return res.json();
}

/**
 * Create a fresh session on the backend and get back a session_id.
 * @returns {Promise<{session_id: string}>}
 */
export async function createSession() {
  const res = await fetch(`${API_URL}/chat/new`, { method: "POST" });
  if (!res.ok) throw new Error("Failed to create session");
  return res.json();
}

/**
 * Search Udemy courses by keyword.
 * @param {string} query  - Keywords
 * @param {number} limit  - Max results (default 10)
 * @returns {Promise<{query, results}>}
 */
export async function getCourses(query, limit = 10) {
  const params = new URLSearchParams({ query, limit: String(limit) });
  const res = await fetch(`${API_URL}/courses?${params}`);
  if (!res.ok) throw new Error("Failed to fetch courses");
  return res.json();
}
