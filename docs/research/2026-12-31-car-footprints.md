# One area per parked car in the quasi-aerial image

Exploration of 2026-12-31. Question from the owner: can the image show where each car stands, as one area per car,
recognised as the same car across several photos, and shown like the traffic-sign layer?

## How cars are made today

`scene_ground.sh` renders a "base" mosaic with labels (`base.labels.tif`): band 1 is the class group of the nearest
photo, band 2 the distance-weighted vote of all photos, band 3 the share of that vote. `4-ground/car_layer.py` keeps
cells where at least 80 % of the vote says `vehicle`. A car body projected onto the ground falls outside its footprint
in a different direction for each photo, so the vote is unanimous only under the car (silhouette intersection). The
result, `cars.geojson`, is a set of blobs: no instance, no orientation, and a row of parked cars becomes one polygon.
The ground image itself cuts out every pixel that any photo calls a vehicle, which makes the black holes.

**Why Obernai has 5 cars.** The vote is not the problem. In the whole Obernai raster only 130 m2 have a vehicle even as
the label of the nearest photo, and 67 m2 as the vote (S017 in Lörrach: 4,709 and 3,772 m2). The parked cars of Obernai
stand at the edge of the rendered strip or beyond it: a parking area beside the road, perpendicular bays. They show as
smears and holes at the edge of the image. A method that starts from the rendered ground cannot find them. Lowering the
share to 50 % gives 11 cars instead of 5.

A first guess, that the rig mask hides the cars, was wrong. Two thirds of the "Car" pixels in Obernai's labels lie
under the rig mask, but they are the camera's own vehicle below the camera, which Vistas calls "Car".

## Two prototypes

Both use only what the chain already has: the Vistas labels of the `labels` step, the poses, `aligned/shifts.json`.
No new model, no download.

1. **From the ground raster** (`pipelines/4-ground/car_instances.py`): vehicle vote of at least 50 %, cleaned,
   components of at least 2 m2, a minimum-area rectangle per component, cut into car lengths (4.8 m) when longer than
   6.5 m, then clamped to car size (1.6 to 2.2 m by 3.6 to 5.6 m). Fast (4 to 12 s per section) but blind outside the
   strip.
2. **From the photos via ground contact points** (`pipelines/4-ground/car_from_photos.py`): per photo and car region,
   the lowest label pixel of each column is where wheels and sill touch the road. Its ray, in map directions with the
   pose loader of the sign layer (`signs/v2/poses.load_section`, already aligned), is cut with the ground plane one
   camera height below the camera, up to 15 m away. The points of all photos are linked (0.35 m) into clusters; a
   cluster seen in at least 3 photos is a car, or a row that is cut into car lengths. The rectangle takes the axis and
   extent of the points. A pass mostly sees one side of a car, so a cluster narrower than 1.6 m is widened to 1.8 m away
   from the camera. Each car carries the number of photos that saw it. Because it does not need the rendered ground,
   it finds cars beyond the strip.

"Same car in several photos" is handled differently from the signs. Signs are points in the air that need
triangulation. A car touches the ground, so one ray and the ground plane give a position, and photos agree because
their contact points land in the same place. No tracking is needed: the poses are known.

## Results (R-308, R-309)

| Place | Photos | Today (`cars.geojson`) | Raster, 50 % | Photos, contact points | Time, contact points |
|---|---|---|---|---|---|
| Obernai, whole route | 957 | 5 | 11 | 55 | 11 s |
| Lörrach S017 | 2,116 | 256 | 345 | 605 | 42 s |
| Lörrach S006 | 1,712 | 245 | 331 | 619 | 29 s |

These are counts, not accuracy. Looking at the overlays (local only, they show the mosaic):

- Obernai, parking area beside the road: 6 cars on the parking area and a row of two on the opposite side get a
  rectangle each. Today there is one blob. One perpendicular car got a parallel rectangle. Cars at the lower edge of
  the image got none.
- Lörrach S017, a residential street with parallel parking on both sides: the rows are marked car by car. Some
  rectangles lie on grass or the sidewalk. These are probably cars in a second row, or cars on private ground seen
  through gaps. Others overlap, where two passes saw the same car from both sides.

No ground truth was counted. The share of false and missed cars is unknown.

## Answers to the questions

1. **Presentation.** A separate vector layer, like `signs.geojson`: an outline with a light transparent fill, one
   polygon per car, with properties (`photos`, `length_m`, `heading_deg`, `widened`). The holes are already black, so
   the outline explains them, and a symbol would hide the kerb. GeoJSON opens directly in JOSM and as a data layer in
   MAID.
2. **Goal.** For OSM, single cars are evidence, not the product: they change daily. The useful product is the parking
   row (side, orientation parallel / diagonal / perpendicular, start and end) for `parking:left|right=*` and
   `parking:*:orientation`. This suggests a second layer derived from the cars. For the image alone, the car rectangles
   already explain the holes.
3. **Detection.** In the photos, not in the ground image. In the ground image cars are smears or holes, and aerial
   models (DOTA-trained YOLO-OBB) would face the wrong domain. The labels step already segments every photo with
   Mask2Former (Vistas), so semantic car pixels cost nothing extra. They do not separate touching cars. Candidates
   for instances (web research 2026-12-31, not tested here):
   - `facebook/mask2former-swin-large-mapillary-vistas-panoptic`: the same classes and similar cost, with instances.
   - RF-DETR-Seg: Apache 2.0 for code and weights, no login, much faster.
   - YOLO11-seg: fast, but AGPL 3.0.
   - SAM 2.1 (Apache) only to refine boxes. Grounding DINO / OWLv2 are not needed for one closed class. SAM 3 needs
     approval to download.
   - The Vistas dataset is non-commercial (CC BY-NC-SA); check this before any commercial use.
4. **Same car across photos.** Through the projection of contact points onto the ground, as in prototype 2. A pass
   needs a time window (as `locate_v2` uses) so that cars of different days are not merged. Cars that moved can be
   flagged when photos passing within a few metres do not see them.
5. **Area.** An oriented rectangle of car size from the contact points. Projected masks give no footprint from one
   side, because the body lands behind the car.
6. **Time per 1,000 photos on the M4.** Contact points and clusters: 14 to 20 s per 1,000 photos on top of the
   existing labels (measured: 11 to 42 s per section). The raster variant: a few seconds per section. An instance
   model would add its own inference time (not measured; the research estimates 0.05 to 0.3 s per image for RF-DETR,
   seconds for Swin-L).

## Recommendation and next step

Keep prototype 2 (contact points from the photos) and drop the raster variant, which cannot see past the strip.
Next step:

- **Ground truth.** Count the parked cars by hand along two streets: one in Lörrach S017, and the parking area in
  Obernai. Then measure recall and precision: a match when the centres are less than 1 m apart.
- **Fixes, in order of what the overlays show:**
  - a time window per pass;
  - drop rectangles whose contact points lie mostly behind another car (second row);
  - use the kerb direction from the labels as a fallback axis.
- **Instances.** Try the panoptic Vistas model on the photos of one section only, so that touching cars separate
  without the split rule.
- **Integration.** Then decide whether `align` writes `cars_v2.geojson` next to `cars.geojson`, and whether a parking-row
  layer follows.

## Check against the Lörrach parking count (R-310)

Colleagues counted the parked vehicles per street edge in Lörrach. They counted left and right, by vehicle class, in
up to five periods, between October and December 2026. The count database (project `loerrach`) was read without
writing to it. 694 of its 716 edges were rebuilt from their OSM node ids (`pipelines/evaluate/count_edges.py`), using
the shortest path over the highways of a local OSM extract. `pipelines/evaluate/compare_counts.py` compares, per edge,
the cars of a layer within 8 m of the edge with the mean count over the periods (cars, vans, lorries and buses; no
motorcycles). It only uses edges that the photos cover to at least 80 % (545 edges, 59.5 km). Counts and photos are
from different days, so this compares orders of magnitude per street, not single cars.

| Layer | Cars within 8 m (counted 2,535) | Correlation per edge | Mean abs. error per edge |
|---|---|---|---|
| Today, `cars.geojson` (blobs, 80 %) | 1,935 | 0.74 | 2.5 |
| Raster, split, 80 % | 1,898 | 0.74 | 2.5 |
| **Raster, split, 50 %** | **2,658** | **0.77** | **2.4** |
| Photos, contact points | 4,848 | 0.71 | 5.4 |

The raster variant with a 50 % share comes closest. The contact points count twice as many cars as were counted. They
also count cars on private ground, see cars from two passes in two places, and their rows are cut wrongly. The model is
not the cause: in a checked photo the Vistas labels outline every parked car, including those at an angle. The loss
happens in the step from labels to positions.

Only parked cars are wanted. The prototype drops clusters whose per-photo centre moves faster than 1 m/s with time, but
moving cars rarely form a cluster at all: 18 were dropped in S001. In the raster, a moving car hardly gets a vote
share of 50 %, because each photo sees it in another place.

**Updated recommendation (D-182).** Follow the raster variant with a 50 % share, which replaces the recommendation
above. Next:

- write `cars_v2.geojson` next to `cars.geojson` in `align`;
- compare per side, which needs the edge direction of the count app;
- look at the edges with the largest errors (`compare_cars_raster_s50.json`).

The Obernai problem, cars beyond the rendered strip, stays open: it needs either a wider strip or the photo route
with a better way to tell instances apart.
