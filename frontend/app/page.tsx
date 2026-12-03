import PredictionForm from "@/components/PredictionForm";
import ServiceStatus from "@/components/ServiceStatus";

export default function Home() {
  return (
    <main className="min-h-screen bg-slate-50 text-slate-900">
      <section className="mx-auto max-w-5xl px-6 py-16 sm:py-24">
        <p className="text-sm font-semibold uppercase tracking-[0.2em] text-sky-700">
          ABIDE research project
        </p>

        <h1 className="mt-4 max-w-4xl text-4xl font-bold tracking-tight sm:text-6xl">
          fMRI pattern estimation for ASD and TD research
        </h1>

        <p className="mt-6 max-w-3xl text-lg leading-8 text-slate-600">
          Upload a compatible preprocessed resting-state fMRI ROI time-series
          file to obtain an educational research-model estimate.
        </p>

        <div className="mt-8 max-w-3xl rounded-xl border border-amber-200 bg-amber-50 p-5 text-sm leading-6 text-amber-900">
          <strong>Research notice:</strong> This is not a clinical tool. A
          prediction does not diagnose autism and does not state an individual
          medical probability.
        </div>

        <ServiceStatus />
        <PredictionForm />
      </section>
    </main>
  );
}