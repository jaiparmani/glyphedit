export const PICTURES = 'image/png,image/jpeg,image/webp,image/heic,image/heif,.png,.jpg,.jpeg,.webp,.heic,.heif'

let input: HTMLInputElement | null = null

/** Open the system's file picker. Must be called from a click or key press. */
export function pickPicture(use: (file: File) => void) {
  if (!input) {
    input = document.createElement('input')
    input.type = 'file'
    input.hidden = true
    input.accept = PICTURES
    input.dataset.testid = 'picture-input'
    document.body.append(input)
  }
  const field = input
  field.value = ''
  field.onchange = () => {
    const file = field.files?.[0]
    if (file) use(file)
  }
  field.click()
}

/** Pictures every browser can show by itself. */
export const isShowable = (file: File) => /^image\/(png|jpeg|webp)$/.test(file.type)

/** How many pixels a JPEG or PNG has, from its first bytes. Null when they do not tell. */
export async function countPixels(file: Blob): Promise<number | null> {
  const data = new DataView(await file.slice(0, 262_144).arrayBuffer())
  try {
    if (data.getUint32(0) === 0x89504e47) return data.getUint32(16) * data.getUint32(20)
    if (data.getUint16(0) !== 0xffd8) return null
    for (let at = 2; ; ) {
      const marker = data.getUint16(at)
      // The start of a frame holds the size. C4, C8 and CC look alike but are something else.
      if (marker >= 0xffc0 && marker <= 0xffcf && ![0xffc4, 0xffc8, 0xffcc].includes(marker))
        return data.getUint16(at + 5) * data.getUint16(at + 7)
      if (marker >> 8 !== 0xff) return null
      at += 2 + data.getUint16(at + 2)
    }
  } catch {
    return null
  }
}

export const isPicture = (file: File) => file.type.startsWith('image/') || /\.(png|jpe?g|webp|hei[cf])$/i.test(file.name)
