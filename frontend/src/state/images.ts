const cache = new Map<string, Promise<HTMLImageElement>>()
const KEEP = 6

/** Same-origin page images, decoded once and kept for the few most recent URLs. */
export function loadImage(url: string): Promise<HTMLImageElement> {
  let promise = cache.get(url)
  if (promise) cache.delete(url)
  else {
    promise = new Promise((resolve, reject) => {
      const image = new Image()
      image.onload = () => resolve(image)
      image.onerror = () => {
        cache.delete(url)
        reject(new Error('The page image could not be loaded.'))
      }
      image.src = url
    })
  }
  cache.set(url, promise)
  while (cache.size > KEEP) cache.delete(cache.keys().next().value as string)
  return promise
}
