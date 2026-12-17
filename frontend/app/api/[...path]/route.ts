import type { NextRequest } from "next/server";

type Context = { params: Promise<{ path: string[] }> };

async function proxy(request: NextRequest, context: Context) {
  const path = (await context.params).path.join("/");
  const operations = ["GET documents", "POST ask", "POST ingest", "POST ingest/text"];
  if (!operations.includes(`${request.method} ${path}`)) {
    return Response.json({ detail: "Unknown operation" }, { status: 404 });
  }

  const base = process.env.API_BASE_URL || "http://127.0.0.1:8000";
  const url = new URL(`/v1/${path}`, base);
  if (path === "ask") url.searchParams.set("query", request.nextUrl.searchParams.get("query") ?? "");

  try {
    const response = await fetch(url, {
      method: request.method,
      headers: { "Content-Type": request.headers.get("content-type") || "application/json" },
      body: path.startsWith("ingest") ? request.body : undefined,
      duplex: "half",
      cache: "no-store",
      signal: request.signal,
    } as RequestInit);

    if (response.status >= 500) {
      return Response.json({ detail: "The API could not complete this request. Check the backend logs." }, { status: 502 });
    }
    return new Response(response.body, {
      status: response.status,
      headers: { "Content-Type": "application/json" },
    });
  } catch {
    return Response.json({ detail: "Can't reach FastAPI. Check that the backend is running and try again." }, { status: 503 });
  }
}

export { proxy as GET, proxy as POST };
