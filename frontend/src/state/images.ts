import { address, inBrowser, isSmall } from '../backend'

const cache = new Map<string, Promise<HTMLImageElement>>()
/** A photo takes 50 MB once decoded. Three are needed at once while a picture is moved. */
const KEEP = inBrowser && isSmall ? 3 : 6

async function decode(path: string): Promise<HTMLImageElement> {
  const { url, release } = await address(path)
  try {
    return await new Promise((resolve, reject) => {
      const image = new Image()
      image.onload = () => resolve(image)
      image.onerror = () => reject(new Error('The page image could not be loaded.'))
      image.src = url
    })
  } finally {
    release()
  }
}

/** Same-origin page images, decoded once and kept for the few most recent URLs. */
export function loadImage(url: string): Promise<HTMLImageElement> {
  let promise = cache.get(url)
  if (promise) cache.delete(url)
  else {
    promise = decode(url)
    promise.catch(() => cache.delete(url))
  }
  cache.set(url, promise)
  while (cache.size > KEEP) cache.delete(cache.keys().next().value as string)
  return promise
}
