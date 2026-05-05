import './globals.css';

export const metadata = {
  title: "CareerBot — AI Course Advisor",
  description:
    "AI-powered career advisor that recommends Udemy courses based on your skills and learning goals.",
  keywords: ["career advisor", "course recommendation", "AI chatbot", "Udemy courses"],
};

export default function RootLayout({ children }) {
  return (
    <html lang="en">
      <body>
        {children}
      </body>
    </html>
  );
}
