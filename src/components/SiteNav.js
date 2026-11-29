"use client";

import Link from "next/link";
import { usePathname } from "next/navigation";

const TABS = [
  { href: "/", label: "Visualizer" },
  { href: "/papers", label: "참고 논문" },
];

// Shared top bar. It is a client component only because it reads the current
// path (usePathname) to underline the active tab.
export default function SiteNav() {
  const pathname = usePathname();

  return (
    <header className="border-b border-gray-200 bg-white px-6 md:px-10">
      <nav className="mx-auto flex max-w-6xl flex-wrap items-center justify-between gap-x-6">
        <Link href="/" className="py-3 font-bold text-gray-900">
          Transformer Visualizer
        </Link>

        <ul className="flex gap-1">
          {TABS.map((tab) => {
            const isActive = pathname === tab.href;

            return (
              <li key={tab.href}>
                <Link
                  href={tab.href}
                  aria-current={isActive ? "page" : undefined}
                  className={`block border-b-2 px-3 py-3 text-sm font-medium transition ${
                    isActive
                      ? "border-blue-600 text-blue-700"
                      : "border-transparent text-gray-600 hover:text-gray-900"
                  }`}
                >
                  {tab.label}
                </Link>
              </li>
            );
          })}
        </ul>
      </nav>
    </header>
  );
}
