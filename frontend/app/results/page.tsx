export const metadata = {
  title: "Results | ABIDE fMRI Research",
};

const metrics = [
  {
    label: "NYU holdout accuracy",
    value: "76.6%",
    detail: "Reference fMRI RBF-SVM result on 175 NYU participants.",
    color: "text-sky-700",
  },
  {
    label: "Balanced accuracy",
    value: "75.8%",
    detail: "Balances performance across ASD and TD groups.",
    color: "text-emerald-700",
  },
  {
    label: "AUC",
    value: "0.815",
    detail: "Ranking performance across possible classification thresholds.",
    color: "text-violet-700",
  },
  {
    label: "Site-grouped validation",
    value: "~63.7%",
    detail: "Development validation across acquisition sites.",
    color: "text-amber-700",
  },
];

export default function ResultsPage() {
  return (
    <main className="relative min-h-screen overflow-hidden bg-slate-50">
      <div
        aria-hidden="true"
        className="absolute -right-32 top-16 h-96 w-96 rounded-full bg-emerald-100/70 blur-3xl"
      />

      <section className="relative mx-auto max-w-5xl px-6 py-16 sm:py-24">
        <div className="mx-auto max-w-3xl text-center">
          <p className="inline-flex rounded-full border border-emerald-200 bg-white/80 px-4 py-2 text-xs font-bold uppercase tracking-[0.18em] text-emerald-800 shadow-sm">
            Research results
          </p>

          <h1 className="mt-6 text-4xl font-bold tracking-tight text-slate-950 sm:text-5xl">
            Results need
            <span className="block text-emerald-700">experimental context.</span>
          </h1>

          <p className="mx-auto mt-6 max-w-2xl text-lg leading-8 text-slate-600">
            These metrics summarize the project&apos;s reference fMRI model.
            They describe group-level experimental evaluation, not individual
            diagnostic accuracy.
          </p>
        </div>

        <div className="mt-14 grid gap-5 sm:grid-cols-2 lg:grid-cols-4">
          {metrics.map((metric) => (
            <article
              className="rounded-2xl border border-slate-200 bg-white p-6 shadow-sm transition hover:-translate-y-1 hover:shadow-lg hover:shadow-slate-900/5"
              key={metric.label}
            >
              <p className="text-sm font-semibold text-slate-600">
                {metric.label}
              </p>

              <p
                className={`mt-4 text-4xl font-bold tracking-tight ${metric.color}`}
              >
                {metric.value}
              </p>

              <p className="mt-4 text-sm leading-6 text-slate-600">
                {metric.detail}
              </p>
            </article>
          ))}
        </div>

        <div className="mt-10 rounded-2xl border border-amber-200 bg-amber-50 p-6 text-sm leading-7 text-amber-950">
          <strong>Interpretation note:</strong> NYU was held out during the
          reported reference model training. However, it appears in other
          historical project analyses, so it should not be described as a
          completely untouched test set across the project&apos;s entire history.
        </div>
      </section>
    </main>
  );
}