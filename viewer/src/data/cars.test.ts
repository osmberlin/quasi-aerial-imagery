import { describe, expect, it } from 'vitest'
import { IDENTITY_ADJUSTMENT } from '../geo/adjustment'
import { lngLatToLocal } from '../geo/coordinates'
import { type Cars, placeCars } from './cars'

const scene = {
  origin: [7.66, 47.61] as [number, number],
  extentMeters: { minX: -10, minY: -10, maxX: 10, maxY: 10 },
}
const corner: [number, number] = [7.6601, 47.6101]
const cars: Cars = {
  type: 'FeatureCollection',
  features: [
    {
      type: 'Feature',
      geometry: { type: 'Polygon', coordinates: [[corner, corner, corner, corner]] },
      properties: { id: 1, photos: 3, certain: true, seen: '27.09.2026 09:10', street: '' },
    },
  ],
}

function firstCorner(result: ReturnType<typeof placeCars>) {
  const [lng, lat] = result.features[0]?.geometry.coordinates[0]?.[0] ?? []
  return lngLatToLocal(scene.origin, [lng ?? 0, lat ?? 0])
}

describe('placeCars', () => {
  it('keeps the position without an adjustment', () => {
    const [x, y] = firstCorner(placeCars(cars, scene, IDENTITY_ADJUSTMENT))
    const [x0, y0] = lngLatToLocal(scene.origin, corner)
    expect(x).toBeCloseTo(x0, 6)
    expect(y).toBeCloseTo(y0, 6)
  })

  it('moves the cars together with the images', () => {
    const [x, y] = firstCorner(placeCars(cars, scene, { ...IDENTITY_ADJUSTMENT, dx: 0.5, dy: -2 }))
    const [x0, y0] = lngLatToLocal(scene.origin, corner)
    expect(x - x0).toBeCloseTo(0.5, 6)
    expect(y - y0).toBeCloseTo(-2, 6)
  })
})
