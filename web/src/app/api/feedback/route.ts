import { forwardBackendRequest } from "@/lib/backend";

export async function POST(request: Request) {
  const body = await request.text();
  return forwardBackendRequest("/feedback", body, "application/json");
}
