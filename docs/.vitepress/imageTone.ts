import fs from 'node:fs'
import path from 'node:path'
import jpeg from 'jpeg-js'
import { PNG } from 'pngjs'

export type ImageTone = 'light-bg' | 'dark-bg' | 'light-diagram' | 'dark-diagram' | 'photo' | 'raw'

const cache = new Map<string, ImageTone>()

function decodePixels(buf: Buffer, ext: string): { width: number; height: number; data: Uint8Array } | null {
  if (ext === '.jpg' || ext === '.jpeg') {
    const decoded = jpeg.decode(buf, { useTArray: true, maxMemoryUsageInMB: 256 })
    return { width: decoded.width, height: decoded.height, data: decoded.data }
  }
  if (ext === '.png') {
    const decoded = PNG.sync.read(buf)
    return { width: decoded.width, height: decoded.height, data: decoded.data }
  }
  return null
}

export function detectLocalImageTone(publicDir: string, src: string): ImageTone | null {
  if (src.includes('#raw')) return 'raw'
  const cleanSrc = src.split('#')[0].split('?')[0]
  if (!cleanSrc.startsWith('/')) return null

  const absPath = path.join(publicDir, cleanSrc.replace(/^\/+/, ''))
  if (cache.has(absPath)) return cache.get(absPath)!
  if (!fs.existsSync(absPath)) return null

  const ext = path.extname(absPath).toLowerCase()
  try {
    const buf = fs.readFileSync(absPath)
    const img = decodePixels(buf, ext)
    if (!img || img.width === 0 || img.height === 0) return null

    const { width, height, data } = img
    const stepX = Math.max(1, Math.floor(width / 64))
    const stepY = Math.max(1, Math.floor(height / 64))
    const borderX = Math.max(1, Math.floor(width * 0.02))
    const borderY = Math.max(1, Math.floor(height * 0.02))

    let edgeCount = 0
    let lightEdge = 0
    let darkEdge = 0
    let transparentEdge = 0

    const sampleEdge = (x: number, y: number) => {
      const idx = (y * width + x) * 4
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

    for (let x = 0; x < width; x += stepX) {
      sampleEdge(x, 0)
      sampleEdge(x, Math.min(height - 1, borderY))
      sampleEdge(x, Math.max(0, height - 1 - borderY))
      sampleEdge(x, height - 1)
    }
    for (let y = borderY; y < height - borderY; y += stepY) {
      sampleEdge(0, y)
      sampleEdge(Math.min(width - 1, borderX), y)
      sampleEdge(Math.max(0, width - 1 - borderX), y)
      sampleEdge(width - 1, y)
    }

    let tone: ImageTone = 'photo'
    if (transparentEdge / edgeCount > 0.6) {
      let fgCount = 0
      let fgLumSum = 0
      for (let y = 0; y < height; y += stepY) {
        for (let x = 0; x < width; x += stepX) {
          const idx = (y * width + x) * 4
          if (data[idx + 3] >= 128) {
            fgCount += 1
            fgLumSum += 0.299 * data[idx] + 0.587 * data[idx + 1] + 0.114 * data[idx + 2]
          }
        }
      }
      const avgLum = fgCount ? fgLumSum / fgCount : 128
      if (avgLum < 110) tone = 'light-diagram'
      else if (avgLum > 175) tone = 'dark-diagram'
    } else if (lightEdge / edgeCount >= 0.72) {
      tone = 'light-bg'
    } else if (darkEdge / edgeCount >= 0.72) {
      tone = 'dark-bg'
    }

    cache.set(absPath, tone)
    return tone
  } catch {
    return null
  }
}
