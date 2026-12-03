import type { Metadata } from "next";
import "./globals.css";

export const metadata: Metadata = {
  title: "ABIDE fMRI Pattern Estimate",
  description: "An educational research interface for ABIDE fMRI pattern estimation.",
};

export default function RootLayout({
  children,
}: Readonly<{
  children: React.ReactNode;
}>) {
  return (
    <html lang="en">
      <body>{children}</body>
    </html>
  );
}