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
    <section className="mt-10 rounded-2xl border border-slate-200 bg-white p-6 shadow-sm sm:p-8">
      <h2 className="text-2xl font-bold">Test a processed fMRI file</h2>

      <p className="mt-3 max-w-2xl text-slate-600">
        Upload a processed CC200 ROI time-series file. Rows must be time
        points, and the file must contain 200 brain-region columns.
      </p>

      <form className="mt-6 space-y-5" onSubmit={handleSubmit}>
        <label
          className={`block cursor-pointer rounded-xl border-2 border-dashed p-6 text-center transition ${
            isDragging
              ? "border-sky-600 bg-sky-100"
              : "border-sky-200 bg-sky-50 hover:border-sky-400"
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
          <span className="block font-semibold text-slate-800">
            Drag and drop a file here
          </span>

          <span className="mt-1 block text-sm text-slate-600">
            or click to select a .1D, .txt, or .csv file
          </span>

          <span className="mt-1 block text-sm text-slate-500">
            Processed CC200 time-series only · Maximum size: 20 MB
          </span>

          <input
            className="sr-only"
            type="file"
            accept=".1D,.txt,.csv,text/plain,text/csv"
            onChange={(event) => selectFile(event.target.files?.[0] ?? null)}
          />
        </label>

        {file ? (
          <div className="rounded-lg border border-slate-200 bg-slate-50 p-4 text-sm text-slate-700">
            Selected file: <strong>{file.name}</strong>
          </div>
        ) : null}

        <button
          className="rounded-lg bg-sky-700 px-5 py-3 font-semibold text-white transition hover:bg-sky-800 disabled:cursor-not-allowed disabled:bg-slate-400"
          type="submit"
          disabled={isLoading}
        >
          {isLoading ? "Processing file..." : "Estimate pattern"}
        </button>
      </form>

      {error ? (
        <p
          className="mt-6 rounded-lg border border-red-200 bg-red-50 p-4 text-sm text-red-800"
          role="alert"
        >
          {error}
        </p>
      ) : null}

      {result ? (
        <section
          className="mt-8 rounded-xl border border-emerald-200 bg-emerald-50 p-6"
          aria-live="polite"
        >
          <p className="text-sm font-semibold uppercase tracking-wide text-emerald-800">
            Model estimate
          </p>

          <h3 className="mt-2 text-2xl font-bold text-slate-900">
            The model leans toward: {result.prediction}
          </h3>

          <div className="mt-6 space-y-5">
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
          </div>

          <p className="mt-6 text-sm leading-6 text-slate-700">
            File: <strong>{result.filename}</strong> · {result.n_timepoints}{" "}
            time points · {result.n_rois} brain regions
          </p>

          <p className="mt-4 text-sm leading-6 text-slate-700">
            <strong>Important:</strong> {result.note}
          </p>
        </section>
      ) : null}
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
      <div className="flex items-center justify-between gap-4 text-sm font-semibold text-slate-800">
        <span>{label}</span>
        <span>{value.toFixed(1)}%</span>
      </div>

      <div className="mt-2 h-3 overflow-hidden rounded-full bg-slate-200">
        <div
          className={`h-full rounded-full ${colorClassName}`}
          style={{ width: `${value}%` }}
        />
      </div>
    </div>
  );
}