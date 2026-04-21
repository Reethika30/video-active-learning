import "./globals.css";
import type { Metadata } from "next";

export const metadata: Metadata = {
  title: "Video Active-Learning Loop",
  description:
    "Auto-labeling + active learning for video annotation — SAM 2, uncertainty-based review queue, closed-loop corrections.",
};

export default function RootLayout({ children }: { children: React.ReactNode }) {
  return (
    <html lang="en">
      <body>{children}</body>
    </html>
  );
}
