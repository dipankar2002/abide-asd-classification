export const metadata = {
  title: "Results | ABIDE fMRI Research",
};

const metrics = [
  {
    label: "NYU holdout accuracy",
    value: "76.6%",
    detail: "Reference fMRI RBF-SVM result on 175 NYU participants.",
  },
  {
    label: "Balanced accuracy",
    value: "75.8%",
    detail: "Balances performance across ASD and TD groups.",
  },
  {
    label: "AUC",
    value: "0.815",
    detail: "Ranking performance across possible decision thresholds.",
  },
  {
    label: "Site-grouped validation",
    value: "~63.7%",
    detail: "Development validation across acquisition sites.",
  },
];

export default function ResultsPage() {
  return (
    <main className="min-h-screen bg-slate-50">
      <section className="mx-auto max-w-5xl px-6 py-16 sm:py-24">
        <p className="text-sm font-semibold uppercase tracking-[0.2em] text-sky-700">
          Research results
        </p>

        <h1 className="mt-4 text-4xl font-bold tracking-tight text-slate-900 sm:text-5xl">
          Evaluate every result in its experimental context
        </h1>

        <p className="mt-6 max-w-3xl text-lg leading-8 text-slate-600">
          These values summarize the project&apos;s reported reference fMRI
          model. They describe group-level experimental evaluation, not the
          reliability of an individual prediction.
        </p>

        <div className="mt-12 grid gap-5 sm:grid-cols-2 lg:grid-cols-4">
          {metrics.map((metric) => (
            <article
              className="rounded-2xl border border-slate-200 bg-white p-6 shadow-sm"
              key={metric.label}
            >
              <p className="text-sm font-semibold text-slate-600">
                {metric.label}
              </p>

              <p className="mt-3 text-4xl font-bold tracking-tight text-sky-700">
                {metric.value}
              </p>

              <p className="mt-3 text-sm leading-6 text-slate-600">
                {metric.detail}
              </p>
            </article>
          ))}
        </div>

        <div className="mt-10 rounded-xl border border-amber-200 bg-amber-50 p-6 text-sm leading-7 text-amber-950">
          <strong>Important evaluation note:</strong> NYU was held out during
          the reported reference model training. However, it appears in other
          historical project analyses, so it should not be described as a fully
          untouched test set across the entire project history.
        </div>
      </section>
    </main>
  );
}