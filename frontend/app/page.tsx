import PredictionForm from "@/components/PredictionForm";
import ServiceStatus from "@/components/ServiceStatus";

export default function Home() {
  return (
    <main className="relative min-h-screen overflow-hidden bg-slate-50 text-slate-900">
      <div
        aria-hidden="true"
        className="absolute -left-32 -top-32 h-96 w-96 rounded-full bg-sky-200/50 blur-3xl"
      />

      <div
        aria-hidden="true"
        className="absolute -right-32 top-80 h-96 w-96 rounded-full bg-emerald-100/60 blur-3xl"
      />

      <section className="relative mx-auto max-w-5xl px-6 pb-20 pt-16 sm:pb-28 sm:pt-24">
        <div className="mx-auto max-w-3xl text-center">
          <p className="inline-flex rounded-full border border-sky-200 bg-white/80 px-4 py-2 text-xs font-bold uppercase tracking-[0.18em] text-sky-800 shadow-sm">
            ABIDE research project
          </p>

          <h1 className="mt-6 text-4xl font-bold tracking-tight text-slate-950 sm:text-6xl">
            fMRI pattern estimation,
            <span className="block text-sky-700">designed for research.</span>
          </h1>

          <p className="mx-auto mt-6 max-w-2xl text-base leading-7 text-slate-600 sm:text-lg">
            Upload a compatible processed resting-state fMRI time-series file
            to receive an educational research-model estimate.
          </p>
        </div>

        <div className="mx-auto mt-10 w-full max-w-3xl">
          <ServiceStatus />
        </div>

        <div className="mx-auto mt-4 w-full max-w-3xl">
          <PredictionForm />
        </div>

        <div className="mx-auto mt-8 max-w-3xl rounded-xl border border-amber-200 bg-amber-50/90 px-5 py-4 text-sm leading-6 text-amber-950">
          <strong>Research notice:</strong> This is not a clinical tool. A
          prediction does not diagnose autism and does not state an
          individual medical probability.
        </div>
      </section>
    </main>
  );
}