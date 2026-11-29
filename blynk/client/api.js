/**
 * Averages images through the backend `POST /processImages` endpoint.
 *
 * Files are sent as multipart form data under the `images` field, matching the
 * `list[UploadFile]` parameter on the FastAPI route. The backend expands every
 * image to the largest width and height, pins each one to the top-right corner,
 * and averages the images covering each pixel. Pixels covered by no image are
 * returned as black.
 *
 * @param images Files[] - Files to average. At least one is required; 5-10 is the
 * @param op string - The operation to perform. Currently only `average` is supported.
 * expected range. Values normally come from a file input's `files` collection.
 * @returns Promise<Blob> - A promise resolving to a PNG `Blob` with the averaged image. Pass it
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
async function processImages(images, op) {
  const t0 = performance.now();
  const body = new FormData();
  images.forEach(image => body.append('images', image))
  console.log('processImages FormData:', (performance.now() - t0).toFixed(1), 'ms');

  const t1 = performance.now();
  const response = await fetch(`/processImages?op=${op}`, { method: 'POST', body })
  console.log('processImages fetch:', (performance.now() - t1).toFixed(1), 'ms');

  if (!response.ok) {
    const payload = await response.json().catch(() => null);
    throw new Error(payload?.detail ?? `Request failed: ${response.status}`);
  }

  const contentType = response.headers.get('content-type')
  if (!contentType?.startsWith('image/')) {
    throw new Error(`Expected an image response, got ${contentType ?? 'no content type'}`)
  }

  const t2 = performance.now();
  const blob = await response.blob();
  console.log('processImages blob:', (performance.now() - t2).toFixed(1), 'ms');
  return blob;
}
