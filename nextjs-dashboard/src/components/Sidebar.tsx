"use client";

import Link from "next/link";
import { usePathname } from "next/navigation";

export default function Sidebar() {
  const pathname = usePathname();

  const links = [
    { href: "/", label: "Overview", icon: "📊" },
    { href: "/data-preprocessing", label: "Data Preprocessing", icon: "🔄" },
    { href: "/xgboost", label: "XGBoost Feature Importance", icon: "📈" },
    { href: "/causal-diagram", label: "Causal Diagram", icon: "🕸️" },
    { href: "/academic-paper", label: "Academic Paper", icon: "📄" },
  ];

  return (
    <aside className="w-64 bg-white dark:bg-zinc-900 border-r border-gray-200 dark:border-zinc-800 flex flex-col h-full sticky top-0 transition-colors duration-300">
      <div className="p-6">
        <h1 className="text-xl font-bold bg-gradient-to-r from-blue-600 to-indigo-600 bg-clip-text text-transparent">
          AI4Hope
        </h1>
        <p className="text-xs text-gray-500 dark:text-gray-400 mt-2">
          Causal Discovery & Risk Prediction
        </p>
      </div>

      <nav className="flex-1 px-4 space-y-2 mt-4">
        {links.map((link) => {
          const isActive = pathname === link.href;
          return (
            <Link
              key={link.href}
              href={link.href}
              className={`flex items-center gap-3 px-4 py-3 rounded-xl transition-all duration-200 ${
                isActive
                  ? "bg-blue-50 text-blue-700 dark:bg-blue-900/30 dark:text-blue-400 shadow-sm"
                  : "text-gray-600 dark:text-gray-400 hover:bg-gray-100 dark:hover:bg-zinc-800/50 hover:text-gray-900 dark:hover:text-gray-200"
              }`}
            >
              <span className="text-xl">{link.icon}</span>
              <span className="font-medium text-sm">{link.label}</span>
            </Link>
          );
        })}
      </nav>

      <div className="p-6 border-t border-gray-200 dark:border-zinc-800">
        <div className="text-xs text-center text-gray-500 dark:text-gray-500">
          Big Data Competition 2024
        </div>
      </div>
    </aside>
  );
}
