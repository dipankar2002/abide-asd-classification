export const metadata = {
  title: "Methodology | ABIDE fMRI Research",
};

const steps = [
  {
    number: "01",
    title: "Processed fMRI input",
    text: "The application accepts a preprocessed CC200 ROI time-series file. Each column represents one of 200 brain regions, and each row represents a scan time point.",
  },
  {
    number: "02",
    title: "Functional connectivity",
    text: "The backend calculates correlations between pairs of brain regions. The lower triangle of the 200 × 200 correlation matrix produces 19,900 connectivity features.",
  },
  {
    number: "03",
    title: "Saved research model",
    text: "The existing calibrated SVM model processes the connectivity features and returns an ASD-like or TD-like research estimate.",
  },
  {
    number: "04",
    title: "Interpret results carefully",
    text: "The output is a model estimate based on this research dataset. It is not a diagnosis, a clinical decision, or an individual probability of ASD.",
  },
];

export default function MethodologyPage() {
  return (
    <main className="min-h-screen bg-slate-50">
      <section className="mx-auto max-w-5xl px-6 py-16 sm:py-24">
        <p className="text-sm font-semibold uppercase tracking-[0.2em] text-sky-700">
          Methodology
        </p>

        <h1 className="mt-4 text-4xl font-bold tracking-tight text-slate-900 sm:text-5xl">
          From processed signals to a research-model estimate
        </h1>

        <p className="mt-6 max-w-3xl text-lg leading-8 text-slate-600">
          This interface uses the existing ABIDE research pipeline. It does not
          perform raw MRI preprocessing and does not train a new model during
          prediction.
        </p>

        <div className="mt-12 grid gap-5 md:grid-cols-2">
          {steps.map((step) => (
            <article
              className="rounded-2xl border border-slate-200 bg-white p-6 shadow-sm"
              key={step.number}
            >
              <p className="text-sm font-bold text-sky-700">{step.number}</p>

              <h2 className="mt-3 text-xl font-bold text-slate-900">
                {step.title}
              </h2>

              <p className="mt-3 leading-7 text-slate-600">{step.text}</p>
            </article>
          ))}
        </div>
      </section>
    </main>
  );
}