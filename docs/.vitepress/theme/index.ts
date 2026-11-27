import DefaultTheme from 'vitepress/theme'
import type { Theme } from 'vitepress'
import './custom.css'

function classifyImage(img: HTMLImageElement) {
  if (img.dataset.imgTone) return
  if (img.src.includes('#raw')) {
    img.dataset.imgTone = 'raw'
    return
  }
  if (!img.complete || img.naturalWidth === 0) {
    img.addEventListener('load', () => classifyImage(img), { once: true })
    return
  }

  try {
    const size = 64
    const canvas = document.createElement('canvas')
    canvas.width = size
    canvas.height = size
    const ctx = canvas.getContext('2d', { willReadFrequently: true })
    if (!ctx) return
    ctx.drawImage(img, 0, 0, size, size)
    const { data } = ctx.getImageData(0, 0, size, size)

    let edgeCount = 0
    let lightEdge = 0
    let darkEdge = 0
    let transparentEdge = 0

    const sampleEdge = (x: number, y: number) => {
      const idx = (y * size + x) * 4
      const r = data[idx]
      const g = data[idx + 1]
      const b = data[idx + 2]
      const a = data[idx + 3]
      edgeCount += 1
      if (a < 128) {
        transparentEdge += 1
        return
      }
      const lum = 0.299 * r + 0.587 * g + 0.114 * b
      const sat = (Math.max(r, g, b) - Math.min(r, g, b)) / 255
      if (lum > 225 && sat < 0.12) lightEdge += 1
      else if (lum < 55 && sat < 0.18) darkEdge += 1
    }

    // Sample 2px border around all four edges
    for (let x = 0; x < size; x++) {
      sampleEdge(x, 0)
      sampleEdge(x, 1)
      sampleEdge(x, size - 2)
      sampleEdge(x, size - 1)
    }
    for (let y = 2; y < size - 2; y++) {
      sampleEdge(0, y)
      sampleEdge(1, y)
      sampleEdge(size - 2, y)
      sampleEdge(size - 1, y)
    }

    if (transparentEdge / edgeCount > 0.6) {
      let fgCount = 0
      let fgLumSum = 0
      for (let i = 0; i < data.length; i += 4) {
        if (data[i + 3] >= 128) {
          fgCount += 1
          fgLumSum += 0.299 * data[i] + 0.587 * data[i + 1] + 0.114 * data[i + 2]
        }
      }
      const avgLum = fgCount ? fgLumSum / fgCount : 128
      if (avgLum < 110) img.dataset.imgTone = 'light-diagram'
      else if (avgLum > 175) img.dataset.imgTone = 'dark-diagram'
      else img.dataset.imgTone = 'photo'
    } else if (lightEdge / edgeCount >= 0.72) {
      img.dataset.imgTone = 'light-bg'
    } else if (darkEdge / edgeCount >= 0.72) {
      img.dataset.imgTone = 'dark-bg'
    } else {
      img.dataset.imgTone = 'photo'
    }
  } catch {
    // Cross-origin or tainted canvas: gracefully fall back without breaking rendering
    img.dataset.imgTone = 'photo'
  }
}

function scanDocImages() {
  if (typeof document === 'undefined') return
  document.querySelectorAll<HTMLImageElement>('.vp-doc img').forEach(classifyImage)
}

export default {
  extends: DefaultTheme,
  enhanceApp({ router }) {
    if (typeof window === 'undefined') return
    const run = () => requestAnimationFrame(scanDocImages)
    window.addEventListener('DOMContentLoaded', run)
    run()
    const prevAfter = router.onAfterRouteChanged
    router.onAfterRouteChanged = (to) => {
      prevAfter?.(to)
      run()
    }
  },
} satisfies Theme
