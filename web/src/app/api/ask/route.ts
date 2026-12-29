import { forwardBackendRequest } from "@/lib/backend";

export async function POST(request: Request) {
  const body = await request.text();
  return forwardBackendRequest("/ask", body, "text/event-stream");
}
