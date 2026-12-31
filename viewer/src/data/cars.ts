import { useQuery } from '@tanstack/react-query'
import type { FeatureCollection, Polygon } from 'geojson'
import { z } from 'zod'
import { type Adjustment, applyAdjustment, extentCentre } from '../geo/adjustment'
import { lngLatToLocal, localToLngLat } from '../geo/coordinates'
import type { Scene } from './manifest'

/** One footprint per parked car of one visit, in WGS84 (docs/research/2026-12-31-car-footprints.md). */

const CarSchema = z.object({
  type: z.literal('Feature'),
  geometry: z.object({
    type: z.literal('Polygon'),
    coordinates: z.array(z.array(z.tuple([z.number(), z.number()]))),
  }),
  properties: z.object({
    id: z.number().int(),
    /** Number of photos that show this car. */
    photos: z.number().int(),
    /** False for a car that only one photo shows, or whose outline fits badly. */
    certain: z.boolean(),
    /** Local time of the first photo, ready to show. */
    seen: z.string(),
    street: z.string(),
  }),
})

const CarsSchema = z.object({
  type: z.literal('FeatureCollection'),
  features: z.array(CarSchema),
})

export type Cars = z.infer<typeof CarsSchema>
export type CarProperties = z.infer<typeof CarSchema>['properties']

async function loadCars(url: string): Promise<Cars> {
  const response = await fetch(url)
  if (!response.ok) throw new Error(`Autos nicht gefunden: ${url}`)
  return CarsSchema.parse(await response.json())
}

/** The cars of the scene, or undefined while loading and for scenes without a car layer. */
export function useCars(scene: Scene, dataBaseUrl: string) {
  const file = scene.cars?.file
  return useQuery({
    queryKey: ['cars', dataBaseUrl, file],
    queryFn: () => loadCars(`${dataBaseUrl}${file}`),
    enabled: file !== undefined,
    staleTime: Number.POSITIVE_INFINITY,
  })
}

/** Moves the cars together with the images when the user adjusts the scene. */
export function placeCars(
  cars: Cars,
  scene: Pick<Scene, 'origin' | 'extentMeters'>,
  adjustment: Adjustment,
): FeatureCollection<Polygon, CarProperties> {
  const centre = extentCentre(scene.extentMeters)
  return {
    type: 'FeatureCollection',
    features: cars.features.map((car) => ({
      ...car,
      geometry: {
        type: 'Polygon',
        coordinates: car.geometry.coordinates.map((ring) =>
          ring.map((point) =>
            localToLngLat(
              scene.origin,
              applyAdjustment(lngLatToLocal(scene.origin, point), adjustment, centre),
            ),
          ),
        ),
      },
    })),
  }
}
