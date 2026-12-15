import type { Metadata, Viewport } from "next";
import { Geist, Geist_Mono, Instrument_Serif } from "next/font/google";
import "./globals.css";
import { InstallSw } from "@/components/InstallSw";

const sans = Geist({ variable: "--font-geist-sans", subsets: ["latin"] });
const mono = Geist_Mono({ variable: "--font-geist-mono", subsets: ["latin"] });
const serif = Instrument_Serif({ variable: "--font-serif", subsets: ["latin"], weight: "400", style: ["normal", "italic"] });

const base = process.env.NEXT_PUBLIC_BASE_PATH ?? "";

export const metadata: Metadata = {
  title: "Onset — every rep, read in real time",
  description: "A live form checker that grades every rep from your camera. Pose estimation and a learned fault model run on your device; video never leaves the browser.",
  manifest: `${base}/manifest.webmanifest`,
  appleWebApp: { capable: true, title: "Onset", statusBarStyle: "black-translucent" },
  icons: { icon: `${base}/icon.svg`, apple: `${base}/icon-192.png` },
};

export const viewport: Viewport = { themeColor: "#0a0a0b", colorScheme: "dark" };

export default function RootLayout({ children }: LayoutProps<"/">) {
  return (
    <html lang="en" className={`${sans.variable} ${mono.variable} ${serif.variable} h-full antialiased`}>
      <body className="min-h-full flex flex-col">
        {children}
        <InstallSw />
        <div className="grain" aria-hidden />
      </body>
    </html>
  );
}
