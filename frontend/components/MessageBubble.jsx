"use client";
import CourseCard from "./CourseCard";

export default function MessageBubble({ message }) {
  const { role, text, courses = [] } = message;
  const isUser = role === "user";

  if (isUser) {
    return (
      <div className="msg-row-user">
        <div className="msg-user">
          {text}
        </div>
      </div>
    );
  }

  return (
    <div className="msg-row-bot">
      <div className="bot-avatar">🤖</div>
      <div className="msg-bot">
        <p style={{ whiteSpace: "pre-wrap", wordBreak: "break-word" }}>{text}</p>
        
        {courses && courses.length > 0 && (
          <div className="cards-row">
            {courses.slice(0, 3).map((course, i) => (
              <CourseCard key={course.url || i} course={course} />
            ))}
          </div>
        )}
      </div>
    </div>
  );
}
