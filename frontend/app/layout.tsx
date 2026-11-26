import "./globals.css";
import { AppShell } from "./shell";
export const metadata = {
  title: "Intellinex · Property monitoring",
  description:
    "Monitor property cameras, configure detection zones and review alert snapshots.",
};
export default function Layout({ children }: { children: React.ReactNode }) {
  return (
    <html lang="en">
      <body>
        <AppShell>{children}</AppShell>
      </body>
    </html>
  );
}
