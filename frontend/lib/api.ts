export type PredictionResult = {
  filename: string;
  prediction: string;
  probability_asd: number;
  probability_td: number;
  n_timepoints: number;
  n_rois: number;
  note: string;
};

const apiBaseUrl =
  process.env.NEXT_PUBLIC_API_BASE_URL ?? "http://127.0.0.1:8000";

export async function requestPrediction(
  file: File,
): Promise<PredictionResult> {
  const formData = new FormData();
  formData.append("file", file);

  const response = await fetch(`${apiBaseUrl}/predict`, {
    method: "POST",
    body: formData,
  });

  const payload: unknown = await response.json().catch(() => null);

  if (!response.ok) {
    const detail =
      typeof payload === "object" &&
      payload !== null &&
      "detail" in payload &&
      typeof payload.detail === "string"
        ? payload.detail
        : "Prediction failed. Please check the uploaded file.";

    throw new Error(detail);
  }

  return payload as PredictionResult;
}

export type ApiHealth = {
  status: string;
  model_file_present: boolean;
  note: string;
};

export async function getApiHealth(): Promise<ApiHealth> {
  const response = await fetch(`${apiBaseUrl}/health`, {
    cache: "no-store",
  });

  if (!response.ok) {
    throw new Error("The prediction API is unavailable.");
  }

  return response.json() as Promise<ApiHealth>;
}