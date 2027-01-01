import { Layer, Popup, Source } from 'react-map-gl/maplibre'
import { type CarProperties, placeCars, useCars } from '../data/cars'
import type { Scene } from '../data/manifest'
import type { Adjustment } from '../geo/adjustment'
import type { LngLat } from '../geo/coordinates'

const SOURCE_ID = 'cars'
export const CAR_FILL_ID = 'cars-fill'
const CAR_LINE_ID = 'cars-line'
export const CAR_LAYER_IDS = [CAR_FILL_ID, CAR_LINE_ID]

export const CAR_COLOR = '#1d4ed8'
export const CAR_UNCERTAIN_COLOR = '#ea580c'
export const CAR_DRIVING_COLOR = '#ffffff'

const IS_DRIVING = ['==', ['get', 'driving'], true]

const COLOR_BY_CERTAINTY = [
  'case',
  IS_DRIVING,
  CAR_DRIVING_COLOR,
  ['get', 'certain'],
  CAR_COLOR,
  CAR_UNCERTAIN_COLOR,
] as unknown as string

type CarLayerProps = { scene: Scene; dataBaseUrl: string; adjustment: Adjustment }

/** A car that may have been driving is only an outline. The invisible fill still takes the click. */
const FILL_OPACITY = ['case', IS_DRIVING, 0, 0.35] as unknown as number

/** One outline with a light fill per parked car, above the result images. */
export function CarLayer({ scene, dataBaseUrl, adjustment }: CarLayerProps) {
  const { data } = useCars(scene, dataBaseUrl)
  if (!data) return null
  return (
    <>
      <Source id={SOURCE_ID} type="geojson" data={placeCars(data, scene, adjustment)} />
      <Layer
        id={CAR_FILL_ID}
        type="fill"
        source={SOURCE_ID}
        paint={{ 'fill-color': COLOR_BY_CERTAINTY, 'fill-opacity': FILL_OPACITY }}
      />
      <Layer
        id={CAR_LINE_ID}
        type="line"
        source={SOURCE_ID}
        paint={{ 'line-color': COLOR_BY_CERTAINTY, 'line-width': 2 }}
      />
    </>
  )
}

export type SelectedCar = { sceneId: string; position: LngLat; car: CarProperties }

export function CarPopup({ selected, onClose }: { selected: SelectedCar; onClose: () => void }) {
  const { position, car } = selected
  return (
    <Popup
      longitude={position[0]}
      latitude={position[1]}
      onClose={onClose}
      closeOnClick={false}
      offset={8}
    >
      <p className="text-sm font-semibold">
        Auto {car.id}
        {car.street && `, ${car.street}`}
      </p>
      <p className="text-sm">
        {car.photos === 1 ? 'In 1 Foto' : `In ${car.photos} Fotos`}, {car.seen} Uhr
      </p>
      {car.driving && <p className="text-sm">Fuhr vielleicht gerade</p>}
      {!car.certain && <p className="text-sm text-orange-800">Unsicher, bitte im Foto prüfen</p>}
    </Popup>
  )
}
