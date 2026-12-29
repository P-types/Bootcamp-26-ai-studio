export function getBackendRequest(path: string, body: string, accept: string) {
  const apiUrl = process.env.CAREVOICE_API_URL ?? "http://127.0.0.1:8000";
  const apiKey = process.env.CAREVOICE_API_KEY;
  if (!apiKey) {
    return {
      error: Response.json(
        { detail: "CAREVOICE_API_KEY is not configured for the web app." },
        { status: 503 },
      ),
    };
  }

  const url = new URL(path.replace(/^\//, ""), `${apiUrl.replace(/\/+$/, "")}/`);
  return {
    url,
    init: {
      method: "POST",
      headers: {
        Accept: accept,
        "Content-Type": "application/json",
        "X-API-Key": apiKey,
      },
      body,
      cache: "no-store" as const,
    },
  };
}

export async function forwardBackendRequest(
  path: string,
  body: string,
  accept: string,
) {
  const request = getBackendRequest(path, body, accept);
  if ("error" in request) return request.error;

  try {
    const response = await fetch(request.url, request.init);
    return new Response(response.body, {
      status: response.status,
      headers: {
        "Cache-Control": "no-store",
        "Content-Type":
          response.headers.get("content-type") ?? "application/json",
      },
    });
  } catch (error) {
    console.error("Could not reach the CareVoice API", error);
    return Response.json(
      { detail: "The CareVoice API is unavailable. Try again shortly." },
      { status: 502 },
    );
  }
}
