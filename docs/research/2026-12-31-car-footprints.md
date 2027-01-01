# One area per parked car in the quasi-aerial image

Exploration of 2026-12-31, rewritten the same day after three independent reviews. Question from the owner: can we show
where each car stands, as one area per parked car, recognised as the same car across several photos, and shown like the
traffic-sign layer? Benchmark from the owner: colleagues counted the cars in Lörrach per street edge and side from the
same 360° photos, so a good method should reach about ±1 per side.

## Result in short

- The two prototypes are not good enough, and tuning them will not fix it. Both melt car pixels of all photos together
  on the ground and guess afterwards how many cars that is.
- Recommended (D-183): separate the cars **in each photo** (instances), follow them through the photos of **one visit**
  along the street, and fit the rectangle last. The count comes from following, the area from the fit.
- The deciding test passed (R-312): in the 24 densest photos the instance model found 116 of 117 cars, one pair was
  merged.
- A commercially usable model does the same job about 12 to 20 times faster (R-313): RF-DETR-Seg, about 0.26 s per photo
  for both sides of the street. On 21 street sides with 3+ cars that were not used before, 90 % are within ±1.
- What is left is mostly not a detection error: real parked cars on private ground, and cars in a side street.
- The purpose is a help for the person who counts, not an automatic count (D-185). A first area with 239 footprints
  above the quasi-aerial image is in the viewer (R-314).

## The benchmark

- The counts were made afterwards from the photos. The date in the count database is the date of data entry and says
  nothing about the cars. Only the photo time counts.
- The photos come from ten days (Sept. 20 to 29, 2026), and many streets were ridden several times. A count belongs to
  one visit. The field names (`sunday`, `midday`, `evening`, two spare ones) are placeholders: 28 edges with only
  `sunday` filled were ridden once, on a weekday. How the fields were used still has to be confirmed.
- Until then only edges with exactly one visit are used. A strict set (track along the edge, no second visit) has 167
  edges, 101 of them with rendered ground; those are split by 400 m cells into 66 training and 35 test edges.
- Human error is unknown, because nobody counted twice. ±1 is a wish, not a measured noise level.
- "Within ±1 on all sides" is misleading: most sides are empty, and a detector that always says 0 reaches 68 %. Use
  instead: within ±1 on sides with at least 3 cars, the summed error relative to the count (WAPE), and false cars on
  empty sides, always next to the zero baseline.

## The two prototypes (R-311)

1. **Ground raster** (`car_instances.py`, removed with D-189, still in the git history): cells with a vehicle vote of at least 50 %, cut into car
   lengths.
2. **Contact points** (`car_from_photos.py`, removed as well): the lowest car pixel per image column, cut with the
   ground plane, clustered over the photos.

| Set | Layer | Within ±1, sides with 3+ cars | WAPE | False cars per empty side |
|---|---|---|---|---|
| All covered edges, `sunday` (892 sides, 252 with 3+) | ground raster | 52 % | 47 % | 0.55 |
| | contact points | 32 % | 113 % | 2.11 |
| One visit, Sun Sept. 27 (168 sides, 41 with 3+) | ground raster | 59 % | 63 % | 0.56 |
| | contact points | 51 % | 87 % | 1.25 |

The small set cannot rank the two: the confidence intervals overlap. Neither is near the goal.

Why they fail:

- **No instances.** Touching cars are one region in the semantic labels. Cutting by 4.8 m turns a length into a count;
  perpendicular cars stand about 2.5 m apart.
- **The ground raster is blind at the edge of the strip.** On a side with 26 perpendicular cars it finds 2, on one with
  23 cars 1 (contact points: 22 and 24). The parking area in Obernai is the same case. It also needs rendered ground:
  66 of the 167 clean edges have too little of it and hold 387 of 816 counted cars. The cause is open.
- **Too few photos per car.** Along the track the photos of one visit are 9.2 m apart (median). Often only two of them
  are within 11 m of a place. Requiring three photos drops real cars, and methods that need many views (visual hull,
  plane sweep, splats) starve.
- **Ground projection is weakest where it matters.** At 10 m, 1° of tilt moves a contact point by 0.95 m, 7 cm of camera
  height by 0.37 m. Bumper gaps are smaller than that.
- **All days in one layer.** The contact points add up the cars of all visits (+53 % with one visit, +122 % with two).
  This has to be fixed, but it is not the main error: edges with one visit are not much better.
- The labels are not the cause: in a checked photo they outline every parked car.

## Recommended approach

1. **Instances per photo.** Two wide views square to the street per photo, so that no car is cut at a view border. First
   candidate: the panoptic sibling of the model that the `labels` step already runs
   (`facebook/mask2former-swin-large-mapillary-vistas-panoptic`: same classes, same architecture, probably one inference
   for both results). Second: RF-DETR-Seg (Apache 2.0, faster, trained on COCO). The Vistas weights are non-commercial
   (CC BY-NC); settle that before commercial use.
2. **Follow along the street.** Work in street coordinates (distance along the edge, distance across, side). Errors of
   height and tilt act along the viewing ray, for a car beside the camera that is across the street, so the order of the
   cars along the row stays right. Match one to one between successive photos of one visit, as `signs/locate_v2.py`
   does for signs.
3. **Fit the rectangle last**, with a car size and the direction of the row as soft assumptions. Contact points only up
   to about 8 m, bearings beyond.
4. **One layer per visit**, never mixed. Comparing visits afterwards gives occupancy and the observed supply.
5. **Moving cars** normally do not match: at 30 km/h a car moves 18 m between two photos. Queues need an extra rule.
6. **Public or private** from the position relative to kerb, sidewalk or fence, as a property; no car is deleted.

Fallback if the instances fail: fit car boxes to the semantic masks of one visit with a row assumption.

Not recommended: ground voting (stays only to explain the holes in the image), depth models or splats as the main path
(already failed here, see [failed-explorations.md](../failed-explorations.md)), ready-made 3D box models as the base
(WildDet3D is the strongest of 2026, but needs CUDA and has research terms; an idea for the direction of a car).

No published system does this from 360° photos. The closest, a tricycle with depth cameras in Basel, found 98 % of 283
parked cars, 94 % of the perpendicular ones
([ISPRS 2022](https://isprs-archives.copernicus.org/articles/XLIII-B1-2022/437/2022/isprs-archives-XLIII-B1-2022-437-2022.pdf)).

**What to expect** (simulation with independent errors, so optimistic): with 90 % of the cars found and 5 % false ones,
83 % of the sides with 3+ cars land within ±1; with 95 %, 94 %. ±1 on nearly every long side needs about 97 %.

**Cost:** the present labels take about 1.5 s per photo, 17 hours for 39,600 photos. RF-DETR-Seg adds about 3 hours
(0.26 s per photo, extrapolated). The photos lie on the slow external disk and must be brought back in batches.

## Stage 1: do the masks separate the cars? (R-312)

Yes. Eleven sides, 392 photos, from narrow streets with parallel parking to rows of perpendicular cars.

- One query of the model often covers two similar cars that do not touch, and two queries can share a car. The usual
  panoptic post-processing then drops cars that are clearly visible. Keep all vehicle queries, cut them into pieces that
  do not touch, and remove duplicates.
- Parked cars in narrow streets stand 1 to 1.5 m beside the camera. The view must look down far enough, and at 110° it
  never shows such a car whole. A wider cylindrical view of the side would.
- Match intervals along the street, not centres: many cars are only seen in parts.
- The own helmet is found as a car; the rig masks solve that.
- A first simple count is within ±1 on 5 of 11 sides. It was tuned on these sides, and in the sum it is no better than
  the contact points on them (20 and 19 % error). It is no validation. The errors come from the matching and from cars
  on private ground or on a parallel road.
- Cost: 1.5 to 2.8 s per view, two views per photo: 33 to 62 hours for 39,600 photos on top of the present labels. One
  model has to serve both, or a faster one is needed.
- Licence: the tested weights are non-commercial. RF-DETR-Seg (Apache 2.0) replaces them, see stage 2.

## Stage 2: follow and count with RF-DETR-Seg (R-313)

RF-DETR-Seg Large (Apache 2.0, 145 MB), one cylindrical view per side of the street: 170° wide, from 27° above to 66°
below the horizon. A car beside the camera then fits whole into one view. 69 edges, 1,486 photos, one visit each.

| Street sides | Method | Within ±1, sides with 3+ cars | WAPE | False cars per empty side |
|---|---|---|---|---|
| 58 edges not used before (116 sides, 21 with 3+) | **instances, frozen settings** | 90 % | 48 % | 0.53 |
| | ground raster | 86 % | 37 % | 0.28 |
| | contact points | 62 % | 66 % | 0.64 |
| 11 edges used for tuning, long rows (22 sides, 14 with 3+) | **instances** | 57 % | 29 % | 3.40 (5 sides) |
| | ground raster | 21 % | 71 % | 2.40 |
| | contact points | 29 % | 55 % | 5.60 |

- The gain is in the long and perpendicular rows, where the old methods break down. On quiet streets with few cars the
  ground raster is as good, and it has fewer false cars there. 21 sides cannot rank 90 against 86 %.
- All 59 false cars on empty sides were looked at. Nearly all are real, parked vehicles: in driveways, carports and
  yards, or around the corner in a side street. One is a trailer.
- Assigning a car only to its nearest edge, and only if its near side is at most 1 m beyond the centre line, gives 95 %,
  34 % and 0.36 on the 58 edges. The 1 m was chosen on these edges, so this line is **not** a validation.
- Distance alone cannot separate private from public: perpendicular public bays are as far away as driveways. That needs
  the boundary of the public street area (cadastre) or the kerb.
- Against the Vistas model on the same 392 views: 797 of 953 Vistas masks have the same car (overlap above 0.6), 20 lie in
  a larger mask, 136 have no partner. Of the 45 largest without a partner 44 are the rider's helmet, which Vistas
  takes for a car, and one is a trailer. The smaller 91 were not looked at.
- Input size 1008 px instead of 504 finds more far cars, takes four times as long and did not count better (3 streets).
- The human counts are not always right. On one street 6 left and 4 right were entered, the photos of the
  only visit show 12 cars on the left and none on the right. This inflates the errors of the 11 edges.

## The view: one footprint per car (R-314)

First area: 280 x 300 m in Lörrach, 401 photos of one Sunday morning, 239 cars.

- **Fit.** A simple car body (lower box, narrower cabin) is laid on the ground. Position, direction, length and height are
  searched so that its outline matches the masks of the nearest photos; parts hidden by other cars do not count. This
  needs no contact points and gives the direction of perpendicular and slanted cars.
- **Rows.** A second pass prefers the direction of the neighbours and avoids overlap. Without it several cars
  of a dense row lay across its neighbour.
- **Two detections in one photo are two cars**, however close their first fits are. Merging them lost real cars.
- **Moving cars.** A car seen once each in consecutive photos, along the street and moving on with the camera, is taken
  out. Tested on one car only.
- **Colours.** Blue: seen in two or more photos with a good outline. Orange: please look. All wrong footprints found in
  the check were orange.
- **Independent sign of a good position:** the mosaic has gaps where cars stood, and the footprints cover them. It is not
  a measurement. The mosaic is made of photos of several days, so a footprint can also lie on visible ground.
- The viewer reads the layer from `scenes[].cars` (see the [viewer README](../../viewer/README.md)).

## The whole town (R-315, D-187)

12,145 footprints, 6,888 of them certain, from 18,409 photos, as a PMTiles layer beside the one with the signs.

- **The first area missed a car park.** Its photos were more than 12 m from a street and had been left out, and cars more
  than 9 m from the street line were dropped. The check of R-314 drew only photos of its own list and could not see that.
- **Complete check.** Every vehicle mask within 13 m of a camera must now lie under a footprint. Places without one get a
  second fit that needs no street. 3.8 % of the masks stay without one: driving cars, vans and campers (the car body
  is too small for them), cars on another level than the street, partly hidden cars.
- **One visit per street,** with its time beside the street. Neighbouring streets can show different days.
- **Driving cars.** Cars that ride along over several photos are removed. A car seen once near the middle of the street,
  where the mosaic shows open ground, gets a white outline: about 17 of 30 of these were really driving. Cars waiting at a
  crossing can still look parked.
- **Another level.** The ground is taken at the height of the street. A car on a raised forecourt or in a garage is
  placed too near or too far.

The scripts are now the optional step [`pipelines/cars`](../../pipelines/cars/README.md) (D-189, R-317). Open: vans and campers
need a larger body.

## Plan with stop rules

| Stage | Work | Stop or change if |
|---|---|---|
| 1. Instances only (**passed**, R-312) | about 40 training sides, one visit each, about 400 photos; do the masks separate the cars? | fewer than 95 % of the cars within 10 m found, or more than 5 % merged or split: try the second model, then the fallback |
| 2. Follow and count (**passed**, R-313: 77 % of 35 sides, 90 % of the 21 new ones) | the training sides, against the count | under 70 % of the sides with 3+ cars within ±1 |
| 3. Check (optional since D-185) | unseen test edges, once, settings frozen | under 80 % |
| 4. Pipeline (**done**, D-189) | an optional step of its own, `pipelines/cars`, one visit per street | – |

In parallel, about 30 sides should be counted a second time by another person without seeing the first number, to know
what ±1 means.

## Open questions for the colleagues

- Which visit is in `sunday` and which in `evening`, also on streets that were only ridden on a Thursday?
- 47 `evening` edges have no matching visit in our photos: were they counted from videos or from photos we sorted out?
- Where are the counts of the town centre with both visits?
- Are trailers, campers and cars on private forecourts counted?

## Presentation

Unchanged: a vector layer of its own with an outline and a light fill, one polygon per car, like the sign layer, for
JOSM and MAID. For OpenStreetMap the product is the parking row (side, orientation, extent), derived from the cars of all
visits.
