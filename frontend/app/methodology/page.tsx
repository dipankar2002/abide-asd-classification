export const metadata = {
  title: "Methodology | ABIDE fMRI Research",
};

const workflow = [
  {
    number: "01",
    title: "Processed fMRI input",
    text: "The application accepts a processed CC200 ROI time-series file. Its 200 columns represent brain regions, and its rows represent scan time points.",
  },
  {
    number: "02",
    title: "Functional connectivity",
    text: "The backend calculates correlations between pairs of regions. This converts the input into 19,900 functional-connectivity features.",
  },
  {
    number: "03",
    title: "Saved research model",
    text: "The existing calibrated SVM model evaluates those features and returns an ASD-like or TD-like research estimate.",
  },
  {
    number: "04",
    title: "Careful interpretation",
    text: "The result is a research-model estimate, not a clinical diagnosis, medical decision, or individual probability of ASD.",
  },
];

export default function MethodologyPage() {
  return (
    <main className="relative min-h-screen overflow-hidden bg-slate-50">
      <div
        aria-hidden="true"
        className="absolute -left-32 top-20 h-96 w-96 rounded-full bg-sky-200/40 blur-3xl"
      />

      <section className="relative mx-auto max-w-5xl px-6 py-16 sm:py-24">
        <div className="mx-auto max-w-3xl text-center">
          <p className="inline-flex rounded-full border border-sky-200 bg-white/80 px-4 py-2 text-xs font-bold uppercase tracking-[0.18em] text-sky-800 shadow-sm">
            Methodology
          </p>

          <h1 className="mt-6 text-4xl font-bold tracking-tight text-slate-950 sm:text-5xl">
            From brain signals to a
            <span className="block text-sky-700">research-model estimate.</span>
          </h1>

          <p className="mx-auto mt-6 max-w-2xl text-lg leading-8 text-slate-600">
            The interface uses the project&apos;s existing preprocessing and
            calibrated machine-learning workflow. It does not train a new
            model when you upload a file.
          </p>
        </div>

        <div className="mt-14 grid gap-5 md:grid-cols-2">
          {workflow.map((step) => (
            <article
              className="rounded-2xl border border-slate-200 bg-white p-7 shadow-sm transition hover:-translate-y-1 hover:shadow-lg hover:shadow-slate-900/5"
              key={step.number}
            >
              <span className="inline-flex rounded-xl bg-sky-100 px-3 py-2 text-sm font-bold text-sky-800">
                {step.number}
              </span>

              <h2 className="mt-5 text-xl font-bold text-slate-950">
                {step.title}
              </h2>

              <p className="mt-3 leading-7 text-slate-600">{step.text}</p>
            </article>
          ))}
        </div>

        <aside className="mt-10 rounded-2xl border border-slate-200 bg-white p-6 shadow-sm">
          <p className="text-sm font-bold uppercase tracking-[0.16em] text-slate-500">
            Compatible input
          </p>

          <p className="mt-3 text-lg font-bold text-slate-950">
            Processed CC200 ROI time-series only
          </p>

          <p className="mt-3 max-w-3xl leading-7 text-slate-600">
            Use a <code>.1D</code>, <code>.txt</code>, or <code>.csv</code>{" "}
            file with 200 ROI columns and at least 70 time points. Raw
            <code> .nii</code> and <code> .nii.gz</code> MRI scans are not
            accepted by this application.
          </p>
        </aside>
      </section>
    </main>
  );
}