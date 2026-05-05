"use client";
export default function CourseCard({ course }) {
  const {
    title = "Untitled Course",
    subject = "",
    level = "All Levels",
    price = 0,
    subscribers = 0,
    url = "#",
  } = course;

  const displayPrice = price === 0 ? "Free" : `$${price}`;

  let badgeClass = "card-badge";
  if (level.toLowerCase().includes("beginner")) badgeClass += " badge-beginner";
  else if (level.toLowerCase().includes("intermediate")) badgeClass += " badge-intermediate";
  else if (level.toLowerCase().includes("expert")) badgeClass += " badge-expert";
  else badgeClass += " badge-all";

  return (
    <div className="course-card">
      <div className="card-header">
        <span className={badgeClass}>{level}</span>
        <span className="card-price">{displayPrice}</span>
      </div>
      <h4 className="card-title">{title}</h4>
      {subject && <p className="card-category">{subject}</p>}
      <span className="card-students">{subscribers} students</span>
      <a
        href={url}
        target="_blank"
        rel="noopener noreferrer"
        className="view-btn"
        style={{ textDecoration: "none" }}
      >
        View Course →
      </a>
    </div>
  );
}
