/**
 * Averages images through the backend `POST /processImages` endpoint.
 *
 * Files are sent as multipart form data under the `images` field, matching the
 * `list[UploadFile]` parameter on the FastAPI route. The backend expands every
 * image to the largest width and height, pins each one to the top-right corner,
 * and averages the images covering each pixel. Pixels covered by no image are
 * returned as black.
 *
 * @param images - Files to average. At least one is required; 5-10 is the
 * expected range. Values normally come from a file input's `files` collection.
 * @param api_url - Base URL of the backend, for example `http://localhost:8000`.
 * @returns A promise resolving to a PNG `Blob` with the averaged image. Pass it
 * to `URL.createObjectURL` for an `<img>` source or a download link, and call
 * `URL.revokeObjectURL` when finished.
 * @throws {Error} When no files are supplied, when the request fails, or when
 * the response is not an image. Backend validation errors are surfaced using
 * the response's `detail` field, such as invalid image contents.
 *
 * @remarks
 * The `Content-Type` header is intentionally omitted so the browser can set
 * the multipart boundary. Cross-origin calls require the backend to allow this
 * origin via CORS, or a dev-server proxy in front of the API.
 *
 * @example
 * ```ts
 * const blob = await processImages(Array.from(fileInput.files ?? []), apiUrl)
 * const url = URL.createObjectURL(blob)
 * ```
 */
export async function processImages(images: File[], api_url: string): Promise<Blob> {
  if (images.length === 0) {
    throw new Error('At least one image is required')
  }

  const body = new FormData()
  for (const image of images) {
    body.append('images', image)
  }

  const response = await fetch(`${api_url}/processImages`, {
    method: 'POST',
    body,
  })

  if (!response.ok) {
    const payload = (await response.json().catch(() => null)) as {
      detail?: string
    } | null
    throw new Error(payload?.detail ?? `Request failed: ${response.status}`)
  }

  const contentType = response.headers.get('content-type')
  if (!contentType?.startsWith('image/')) {
    throw new Error(`Expected an image response, got ${contentType ?? 'no content type'}`)
  }

  return response.blob()
}
