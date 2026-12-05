import React from 'react';

const NAV_ITEMS = [
  { href: '#training-lab', label: 'Training Lab' },
  { href: '#chat-playground', label: 'Chat Playground' },
  { href: '#explainer', label: 'What Just Happened?' },
  { href: '#sample-outputs', label: 'Sample Outputs' },
];

export const Header: React.FC = () => {
  return (
    <header className="sticky top-0 z-40 border-b border-slate-800/90 bg-[#0B0F17]/95 backdrop-blur-sm">
      <div className="mx-auto flex max-w-6xl items-center justify-between gap-6 px-4 py-3 sm:px-6">
        <a
          href="#training-lab"
          className="group flex min-w-0 flex-col focus-visible:outline-none focus-visible:ring-2 focus-visible:ring-teal-400 focus-visible:ring-offset-2 focus-visible:ring-offset-[#0B0F17] rounded-sm"
        >
          <span className="font-display text-lg font-bold tracking-tight text-slate-50 whitespace-nowrap group-hover:text-teal-300 transition-colors">
            MiniMind Playground
          </span>
          <span className="hidden sm:block text-xs text-slate-400 truncate">
            Train a tiny neural language model right in your browser
          </span>
        </a>

        <nav
          aria-label="Primary sections"
          className="flex items-center gap-4 sm:gap-6 overflow-x-auto no-scrollbar py-1"
        >
          {NAV_ITEMS.map((item) => (
            <a
              key={item.href}
              href={item.href}
              className="text-xs sm:text-sm font-medium text-slate-300 hover:text-teal-300 hover:underline underline-offset-4 decoration-teal-400/70 transition-colors whitespace-nowrap shrink-0 rounded-sm focus-visible:outline-none focus-visible:ring-2 focus-visible:ring-teal-400 focus-visible:ring-offset-2 focus-visible:ring-offset-[#0B0F17]"
            >
              {item.label}
            </a>
          ))}
        </nav>
      </div>
    </header>
  );
};
