export type Passage = {
  source?: string;
  file?: string;
  page?: number;
  section?: string;
  chunk_index?: number;
  relevence_score?: number;
};

export type Answer = {
  content: string | { text: string; citations?: number[] }[];
  confidence_score: number;
  citations?: { number: number; excerpt: string; source: Passage }[];
  relevant_chunks?: { page_content: string; metadata: Passage }[];
  relevant_fragments?: string[];
  missing_information?: string[];
};

export type DocumentRow = { source: string; page: number; section: string; chunk_count: number };
export type Ingestion = { indexed: number; message: string };

export async function request<T>(path: string, init?: RequestInit): Promise<T> {
  const response = await fetch(`/api/${path}`, init);
  const data = await response.json().catch(() => null);
  if (!response.ok || !data) {
    throw new Error(typeof data?.detail === "string" ? data.detail : "Request failed. Please try again.");
  }
  return data;
}

export function errorMessage(error: unknown) {
  return error instanceof Error ? error.message : "Something went wrong. Please try again.";
}
