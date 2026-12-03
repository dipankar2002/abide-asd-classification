import Link from "next/link";

const navigation = [
  { href: "/", label: "Predict" },
  { href: "/methodology", label: "Methodology" },
  { href: "/results", label: "Results" },
];

export default function SiteHeader() {
  return (
    <header className="border-b border-slate-200 bg-white">
      <div className="mx-auto flex max-w-5xl flex-col gap-4 px-6 py-5 sm:flex-row sm:items-center sm:justify-between">
        <Link
          className="font-bold tracking-tight text-slate-900"
          href="/"
        >
          ABIDE fMRI Research
        </Link>

        <nav aria-label="Main navigation">
          <ul className="flex flex-wrap gap-5 text-sm font-semibold text-slate-600">
            {navigation.map((item) => (
              <li key={item.href}>
                <Link
                  className="transition hover:text-sky-700"
                  href={item.href}
                >
                  {item.label}
                </Link>
              </li>
            ))}
          </ul>
        </nav>
      </div>
    </header>
  );
}