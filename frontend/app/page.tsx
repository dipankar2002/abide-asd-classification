export default function Home() {
  return (
    <main className="min-h-screen bg-slate-50 text-slate-900">
      <section className="mx-auto flex min-h-screen max-w-4xl flex-col justify-center px-6 py-16">
        <p className="mb-3 text-sm font-semibold uppercase tracking-[0.2em] text-sky-700">
          ABIDE research project
        </p>

        <h1 className="max-w-3xl text-4xl font-bold tracking-tight sm:text-6xl">
          fMRI pattern estimation for ASD and TD research
        </h1>

        <p className="mt-6 max-w-2xl text-lg leading-8 text-slate-600">
          A Next.js interface for exploring an existing ABIDE machine-learning
          research model. The prediction workflow will be added in the next step.
        </p>

        <div className="mt-10 rounded-xl border border-amber-200 bg-amber-50 p-5 text-sm leading-6 text-amber-900">
          <strong>Research notice:</strong> This project is an educational
          research prototype. It does not provide a clinical diagnosis or an
          individual medical probability.
        </div>
      </section>
    </main>
  );
}