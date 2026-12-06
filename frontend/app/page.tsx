"use client";

import { useState } from "react";
import {
  runDecisionTrees,
  runKnn,
  runKmeans,
} from "@/services/api";

type Algorithm = "decision-trees" | "knn" | "kmeans";

const ALGORITHMS: { id: Algorithm; label: string }[] = [
  { id: "decision-trees", label: "Decision Trees" },
  { id: "knn", label: "KNN" },
  { id: "kmeans", label: "K-Means" },
];

export default function Home() {
  const [selected, setSelected] = useState<Algorithm>("decision-trees");
  const [result, setResult] = useState<string | null>(null);
  const [error, setError] = useState<string | null>(null);
  const [loading, setLoading] = useState(false);

  const runAlgorithm = async (id: Algorithm) => {
    setLoading(true);
    setResult(null);
    setError(null);
    try {
      const data =
        id === "decision-trees"
          ? await runDecisionTrees()
          : id === "knn"
            ? await runKnn()
            : await runKmeans();
      setResult(data.message || "S'ha completat correctament");
    } catch (err) {
      setError(err instanceof Error ? err.message : "Error inesperat");
    } finally {
      setLoading(false);
    }
  };

  return (
    <main className="min-h-screen flex items-center justify-center p-4 bg-slate-50 text-slate-900">
      <div className="max-w-md w-full space-y-6">
        <div className="text-center">
          <h1 className="text-3xl font-bold tracking-tight">
            Analitzar DataSet en viu
          </h1>
          <p className="mt-2 text-sm text-slate-500">
            Selecciona el algoritme i analitza el teu dataset
          </p>
        </div>

        <div className="bg-white p-6 rounded-2xl shadow-sm border border-slate-200 space-y-4">
          <label className="text-xs font-semibold text-slate-700 uppercase tracking-wider">
            Algoritme
          </label>
          <div className="grid grid-cols-3 gap-3">
            {ALGORITHMS.map((algo) => (
              <button
                key={algo.id}
                type="button"
                onClick={() => setSelected(algo.id)}
                className={`relative flex flex-col items-center justify-center p-4 rounded-xl border transition-all ${
                  selected === algo.id
                    ? "border-indigo-600 bg-indigo-50 shadow-sm"
                    : "border-slate-200 bg-white hover:border-slate-300 hover:bg-slate-50"
                }`}
              >
                <span className={`text-sm font-medium ${
                  selected === algo.id ? "text-indigo-700" : "text-slate-600"
                }`}>
                  {algo.label}
                </span>
              </button>
            ))}
          </div>

          <button
            type="button"
            onClick={() => runAlgorithm(selected)}
            disabled={loading}
            className="w-full py-3 rounded-xl bg-indigo-600 text-white font-semibold hover:bg-indigo-700 disabled:opacity-60 disabled:cursor-not-allowed transition-colors shadow-md"
          >
            {loading ? "Analitzant..." : "Analitzar"}
          </button>

          {error && (
            <div className="p-3 rounded-xl bg-red-50 border border-red-100 text-red-800 text-sm">
              {error}
            </div>
          )}

          {result && (
            <div className="p-3 rounded-xl bg-green-50 border border-green-100 text-green-800 text-sm font-medium">
              {result}
            </div>
          )}
        </div>
      </div>
    </main>
  );
}