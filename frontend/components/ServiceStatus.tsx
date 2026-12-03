"use client";

import { useEffect, useState } from "react";

import { ApiHealth, getApiHealth } from "@/lib/api";

type Status = "checking" | "online" | "offline";

export default function ServiceStatus() {
  const [status, setStatus] = useState<Status>("checking");
  const [health, setHealth] = useState<ApiHealth | null>(null);

  useEffect(() => {
    async function checkApi() {
      try {
        const response = await getApiHealth();
        setHealth(response);
        setStatus("online");
      } catch {
        setStatus("offline");
      }
    }

    void checkApi();
  }, []);

  const styles = {
    checking: "border-slate-200 bg-slate-100 text-slate-700",
    online: "border-emerald-200 bg-emerald-50 text-emerald-800",
    offline: "border-red-200 bg-red-50 text-red-800",
  };

  const message = {
    checking: "Checking prediction API…",
    online: health?.model_file_present
      ? "Prediction API and local model are ready."
      : "Prediction API is running, but the local model file is missing.",
    offline:
      "Prediction API is offline. Start the FastAPI server before uploading a file.",
  };

  return (
    <p
      className={`mt-6 rounded-lg border px-4 py-3 text-sm ${styles[status]}`}
      role="status"
    >
      {message[status]}
    </p>
  );
}