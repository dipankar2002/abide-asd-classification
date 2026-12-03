"use client";

import { DragEvent, FormEvent, useState } from "react";

import { PredictionResult, requestPrediction } from "@/lib/api";

const MAX_FILE_SIZE_BYTES = 20_000_000;
const ALLOWED_SUFFIXES = [".1d", ".txt", ".csv"];

export default function PredictionForm() {
  const [file, setFile] = useState<File | null>(null);
  const [result, setResult] = useState<PredictionResult | null>(null);
  const [error, setError] = useState("");
  const [isLoading, setIsLoading] = useState(false);
  const [isDragging, setIsDragging] = useState(false);

  function selectFile(candidate: File | null) {
    setError("");
    setResult(null);

    if (!candidate) {
      setFile(null);
      return;
    }

    const isAllowed = ALLOWED_SUFFIXES.some((suffix) =>
      candidate.name.toLowerCase().endsWith(suffix),
    );

    if (!isAllowed) {
      setFile(null);
      setError("Use a processed .1D, .txt, or .csv file.");
      return;
    }

    if (candidate.size > MAX_FILE_SIZE_BYTES) {
      setFile(null);
      setError("The selected file is larger than the 20 MB upload limit.");
      return;
    }

    setFile(candidate);
  }

  function handleDrop(event: DragEvent<HTMLLabelElement>) {
    event.preventDefault();
    setIsDragging(false);
    selectFile(event.dataTransfer.files[0] ?? null);
  }

  async function handleSubmit(event: FormEvent<HTMLFormElement>) {
    event.preventDefault();
    setError("");
    setResult(null);

    if (!file) {
      setError("Select a processed .1D, .txt, or .csv file first.");
      return;
    }

    setIsLoading(true);

    try {
      const prediction = await requestPrediction(file);
      setResult(prediction);
    } catch (caughtError) {
      setError(
        caughtError instanceof Error
          ? caughtError.message
          : "Prediction failed. Please try again.",
      );
    } finally {
      setIsLoading(false);
    }
  }

  const asdPercent = result
    ? Math.round(result.probability_asd * 1000) / 10
    : 0;

  const tdPercent = result
    ? Math.round(result.probability_td * 1000) / 10
    : 0;

  return (
    <section className="overflow-hidden rounded-3xl border border-slate-200 bg-white shadow-xl shadow-slate-900/5">
      <div className="border-b border-slate-100 bg-slate-50/80 px-6 py-5 sm:px-8">
        <div className="flex flex-col gap-3 sm:flex-row sm:items-center sm:justify-between">
          <div>
            <p className="text-xs font-bold uppercase tracking-[0.18em] text-sky-700">
              Step 1 · Input
            </p>

            <h2 className="mt-2 text-2xl font-bold text-slate-950">
              Upload a processed fMRI file
            </h2>
          </div>

          <span className="w-fit rounded-full bg-sky-100 px-3 py-1 text-xs font-semibold text-sky-800">
            CC200 ROI time-series
          </span>
        </div>
      </div>

      <div className="p-6 sm:p-8">
        <p className="max-w-2xl text-sm leading-6 text-slate-600">
          Use a processed file with time points in rows and 200 CC200 brain
          region columns. Raw MRI scans are not supported.
        </p>

        <form className="mt-6 space-y-5" onSubmit={handleSubmit}>
          <label
            className={`block cursor-pointer rounded-2xl border-2 border-dashed p-8 text-center transition sm:p-10 ${
              isDragging
                ? "border-sky-600 bg-sky-100"
                : "border-slate-200 bg-slate-50 hover:border-sky-400 hover:bg-sky-50"
            }`}
            onDragEnter={(event) => {
              event.preventDefault();
              setIsDragging(true);
            }}
            onDragOver={(event) => {
              event.preventDefault();
              setIsDragging(true);
            }}
            onDragLeave={() => setIsDragging(false)}
            onDrop={handleDrop}
          >
            <span className="mx-auto flex h-12 w-12 items-center justify-center rounded-2xl bg-sky-100 text-xl text-sky-800">
              ↑
            </span>

            <span className="mt-4 block text-base font-bold text-slate-900">
              Drag and drop your file here
            </span>

            <span className="mt-2 block text-sm text-slate-600">
              or click anywhere in this area to browse files
            </span>

            <span className="mt-4 block text-xs font-medium text-slate-500">
              .1D, .txt, or .csv · 200 ROI columns · maximum 20 MB
            </span>

            <input
              className="sr-only"
              type="file"
              accept=".1D,.txt,.csv,text/plain,text/csv"
              onChange={(event) => selectFile(event.target.files?.[0] ?? null)}
            />
          </label>

          {file ? (
            <div className="flex flex-col gap-3 rounded-xl border border-emerald-200 bg-emerald-50 p-4 sm:flex-row sm:items-center sm:justify-between">
              <div>
                <p className="text-xs font-bold uppercase tracking-wide text-emerald-700">
                  File ready
                </p>

                <p className="mt-1 break-all text-sm font-semibold text-slate-800">
                  {file.name}
                </p>
              </div>

              <button
                className="w-fit text-sm font-semibold text-emerald-800 underline decoration-emerald-300 underline-offset-4 hover:text-emerald-950"
                type="button"
                onClick={() => selectFile(null)}
              >
                Remove
              </button>
            </div>
          ) : null}

          <button
            className="flex w-full items-center justify-center rounded-xl bg-sky-700 px-5 py-4 font-bold text-white shadow-lg shadow-sky-700/20 transition hover:bg-sky-800 disabled:cursor-not-allowed disabled:bg-slate-400 disabled:shadow-none"
            type="submit"
            disabled={isLoading}
          >
            {isLoading
              ? "Processing fMRI features..."
              : "Generate research estimate"}
          </button>
        </form>

        {error ? (
          <p
            className="mt-6 rounded-xl border border-red-200 bg-red-50 p-4 text-sm leading-6 text-red-800"
            role="alert"
          >
            <strong>Unable to process this file.</strong> {error}
          </p>
        ) : null}

        {result ? (
          <section
            className="mt-8 overflow-hidden rounded-2xl border border-emerald-200"
            aria-live="polite"
          >
            <div className="bg-emerald-50 px-6 py-5">
              <p className="text-xs font-bold uppercase tracking-[0.18em] text-emerald-800">
                Step 2 · Research estimate
              </p>

              <h3 className="mt-2 text-2xl font-bold text-slate-950">
                The model leans toward: {result.prediction}
              </h3>
            </div>

            <div className="space-y-6 bg-white p-6">
              <ProbabilityBar
                label="ASD-like pattern"
                value={asdPercent}
                colorClassName="bg-emerald-600"
              />

              <ProbabilityBar
                label="Typical-development (TD)-like pattern"
                value={tdPercent}
                colorClassName="bg-sky-700"
              />

              <div className="grid gap-3 border-t border-slate-100 pt-5 text-sm text-slate-600 sm:grid-cols-2">
                <p>
                  <strong className="text-slate-800">Input:</strong>{" "}
                  {result.n_timepoints} time points
                </p>

                <p>
                  <strong className="text-slate-800">Regions:</strong>{" "}
                  {result.n_rois} CC200 ROIs
                </p>
              </div>

              <p className="text-sm leading-6 text-slate-600">
                <strong className="text-slate-800">Important:</strong>{" "}
                {result.note}
              </p>
            </div>
          </section>
        ) : null}
      </div>
    </section>
  );
}

function ProbabilityBar({
  label,
  value,
  colorClassName,
}: {
  label: string;
  value: number;
  colorClassName: string;
}) {
  return (
    <div>
      <div className="flex items-center justify-between gap-4">
        <span className="text-sm font-semibold text-slate-800">{label}</span>
        <span className="text-lg font-bold text-slate-950">
          {value.toFixed(1)}%
        </span>
      </div>

      <div className="mt-3 h-3 overflow-hidden rounded-full bg-slate-200">
        <div
          className={`h-full rounded-full ${colorClassName}`}
          style={{ width: `${value}%` }}
        />
      </div>
    </div>
  );
}