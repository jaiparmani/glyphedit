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

export const isPicture = (file: File) => file.type.startsWith('image/') || /\.(png|jpe?g|webp|hei[cf])$/i.test(file.name)
