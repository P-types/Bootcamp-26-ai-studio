import type { Metadata } from "next";
import "./globals.css";

export const metadata: Metadata = {
  title: "CareVoice | Grounded support",
  description:
    "Get grounded answers from your CareVoice manuals, with sources you can verify.",
};

export default function RootLayout({ children }: LayoutProps<"/">) {
  return (
    <html lang="en">
      <body>{children}</body>
    </html>
  );
}
