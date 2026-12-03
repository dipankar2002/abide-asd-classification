import type { Metadata } from "next";

import SiteHeader from "@/components/SiteHeader";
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
      <body>
        <SiteHeader />

        {children}

        <footer className="border-t border-slate-200 bg-white">
          <div className="mx-auto max-w-5xl px-6 py-6 text-sm leading-6 text-slate-500">
            Educational research prototype only. This application does not
            provide a clinical diagnosis or individual medical probability.
          </div>
        </footer>
      </body>
    </html>
  );
}