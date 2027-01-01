# Learnings

What you need to know to run the pipeline today, and why it is set up the way it is. Dead ends are in
[failed-explorations.md](failed-explorations.md). Steps and commands are in [recipe.md](recipe.md) and
[../pipelines/README.md](../pipelines/README.md).

Every statement cites its evidence as plain IDs. `R-xxx` rows are runs, in [log/RESULTS.md](log/RESULTS.md).
`D-xxx` rows are decisions, in [log/DECISIONS.md](log/DECISIONS.md).

## Capture

- Use time-lapse video, not a photo series. Frames cut from a video every 1 to 1.5 m gave a camera track that fits
  GPS to 1.4 m. Photo sets with a frame every 2 s (5 to 6 m apart) fit to 3.6 to 6.2 m (R-108, D-089).
- A GoPro MAX 2 time-lapse at 8K with one frame per 0.5 s works. On a bike at 3.3 m/s this gave 957 frames at a median
  spacing of 2.13 m over 2.17 km (R-181). The ingest detects a time-lapse `.360` from its GPS clock (D-105).
- The ingest keeps a frame every 1.5 m by default (D-089, `pipelines/1-ingest/ingest_360_video.py`). Denser frames
  (1.0 m) gave only a small gain in the ground texture score, and 3 m spacing a small loss (R-111).
- On foot with a selfie stick, a 1 s time-lapse at 1.4 m/s was enough: 591 frames over 903 m, all registered (R-205,
  R-206).
- Wait for the GPS fix before you start. On the MAX 2, samples before the first 3D fix carry a wrong date and wrong
  positions. They broke the clock fit in the ingest until it was fixed (R-181). Some captures still contain a few
  fixes that are not 3D (R-205).
- Check both lenses before you start. With one lens covered the black half of the image is flat and the automatic
  helmet mask picked it (R-180).
- Measure the camera height above the ground with a ruler and pass it as `CAMERA_HEIGHT`. A 10 cm error scales the
  ground image by about 5 % (D-076). The built-in calibration (`pipelines/4-ground/calibrate_camera_height.py`) is
  a rough check only. It gave 1.975 m, 1.875 m and 1.812 m where 1.90 m was measured, and 1.925 m where 2.01 m was
  measured. Some runs rested on only two clear image patches (R-182, R-189, R-190, R-206).
- Two cameras on one survey rarely sit at the same height. In Lörrach one was 15 cm lower than assumed; four models gave
  1.78 to 1.81 m on their own (R-282), and the ground of neighbouring rides confirmed it (R-283). The co-registration
  reports the height per camera, the renderer takes it with `--camera-heights` (D-164).
- Do not assume the image centre points along the direction of travel. Riders look left and right. Orientation comes
  from the images, not from GPS (D-065).
- Nothing may move with the camera. A passenger on the rear seat, straps and a bag are all fixed to the rig, so they
  look the same in every frame and give COLMAP matches without parallax. They have to be masked, and they are hard to
  mask well (see Masks). Keep loose parts off the helmet and keep the stick steady.
- Stops give duplicates and no baseline. Drop frames below a minimum speed (`--min-speed`, R-193, R-205). A scene
  where the camera hardly moves has no initial image pair and cannot be reconstructed (R-095).
- Ride important sections once out and once back. COLMAP merges the two passes into one model (R-212, R-190).
- Wide, uniform streets are the weak spot. On the Obernai route the industrial area had about half the tie points per
  frame (251 against 446) and twice the GPS jitter of the rest, and its frames landed 5.7 m from GPS against 2 to 3 m:
  markings appear twice and neighbouring frames do not line up. Speed mattered less (17 against 14 km/h), and one
  pass alone was not the cause: most of the route was ridden once and came out fine (R-215).
- A short strip is enough. The aim is a strip of 1 to 5 m where you can measure a path width. Stretches that are too
  uniform for COLMAP (wide plain path, open sky, no near structure) can fail with no initial pair, so skip them
  (R-193).

## Poses

- Poses come from COLMAP on the native equirectangular camera, with GPS as a position prior
  (`pipelines/3-poses/colmap_poses.sh`, called by `pipelines/run_scene.sh`). All frames of a 35-frame, a 152-frame and
  a 591-frame scene registered (R-084, R-108, R-206). GPS alone is not used for orientation (D-065).
- Use SIFT with spatial matching. Learned features (ALIKED, LightGlue, LoMa) were too slow or too big on a Mac, and
  SIFT at 1600 px scored the same as at 3200 px (R-114, D-091). COLMAP reads images at most 3200 px wide.
- Set the GPS standard deviation to the real quality. On an open sports ground a std of 3 m left a GPS residual of
  15.6 m, a std of 1 m left 6.8 m (R-182). The long Alsace route and all its sections used 1 m (R-189, R-200).
- Do not use GPS altitude to level a model. The altitude spread of 38 m on a flat street tilted a 238-frame model
  by 45 deg (R-086). The altitude prior has a std of 200 m, and the renderer levels each model with the plane through
  the camera centres (D-071, R-087).
- `FLAT_PRIOR=1` sets every altitude prior to the median GPS altitude. It exists for flat sites where the free
  altitude lets a long model curl up (D-109). The route that curled had a vertical extent of 1086 m (R-189). With
  the sky mask below it was 27 m (R-200).
- Mask the sky above 16 deg for COLMAP features (`SKY_ELEV=16`, default since D-116). On a new, smooth, uniform path the
  textured clouds dominate the matches and the reconstruction breaks. With the sky masked, a section that failed
  with no initial pair registered 260 of 291 frames at 2.69 m GPS residual (R-195). All five sections and the whole
  route then reconstructed at GPS level (R-200). It did no harm on an overcast Berlin scene (R-203).
- Use a plain geometric sky cut, not a Vistas sky mask, for COLMAP. The Vistas sky mask made the model collapse
  (R-201). The segmentation labels only reach the ERP from about 9.8 deg above the horizon down (R-204).
- For video under textured clouds the angle is not enough: two thirds of the matches of a 957-frame ride lay on sky.
  Remove those matches with the labels and keep the features (`SKY_FROM_LABELS=1`, D-169). All frames then ended in one
  model (R-290). In photo series clouds carry only 3 to 6 % of the verified matches (R-289).
- A model that registers every frame can still be wrong. A run with all 291 frames registered had a 63 m GPS residual
  because the first 60 % of the track collapsed to a few positions (R-194). Check the GPS residual and the path
  length ratio, not only the registration count.
- Out-and-back passes merge even when GPS puts them apart. On a narrow path GPS had two passes 5.2 to 5.4 m apart. In
  the COLMAP model they were 0.7 to 0.8 m apart, which is correct for a 2 m path (R-212). Raising the GPS std to 5 m
  did not change the result (R-212).
- Accuracy of the poses is GPS level. The model is scaled and placed by a similarity to GPS (scale 0.998 on the
  foot capture, R-206). The whole Alsace route has a mean GPS residual of 3.19 m, its sections 0.50 to 2.24 m, and a
  144-frame section 0.81 m (R-200, R-190). Place a result more accurately only with a reference (see Accuracy).
- Memory is the limit. COLMAP at full settings reached 15.5 GB and rebooted the machine (R-083). With 2 threads and
  `max_image_size` 3200 the same 35 frames registered in 58 s at a peak of 0.99 GB (R-084, D-068). 6 threads and the
  same image size peak at 2.5 GB. The 957-frame route takes 17 to 19 min, against 24 to 27 min with 2 threads (R-227, D-127).
- COLMAP is not repeatable on a whole route. Two runs with the same settings differ by 1.9 to 3.2 m on average and by up
  to 47 m, in the industrial area with few tie points (R-227). On a 144-frame section they differ by 1 cm (R-226).
  A difference between two route models needs a repeat before it can count as an effect.
- 6 threads placed all 957 route frames in both runs, 2 threads 926 and 927 (R-227). The 30 extra frames are the first
  after the GPS fix. They sit 15 m from their GPS positions, and why more threads place them is not known.
- Large surveys take their poses from a global solve instead of COLMAP's mapper (`pipelines/3-poses/global/`, D-159).
  COLMAP still finds features and matches; rotations and positions are then solved from all photo pairs and GPS at once,
  and refined by bundle adjustment. On four Lörrach sections it placed 99 % of the photos, where the mapper placed 74 to 96 %,
  and joined models that were apart (R-271). S001 took 11 instead of 20 minutes.
- Repeating facades (the grid of a car park) match one period further, which looks like standing still. Successive photos
  then fall onto one spot. The mapper did this in 11 pairs of one section; the global solve finds such pairs from GPS and drops them (R-271).
- Models of the global solve have a known vertical axis and say so in `z_up.json`. Renderer, alignment and signs then skip
  the levelling by the camera plane, which is undefined on a straight street (D-159).

## Masks

- The helmet is found by its image structure, not by its colour (`helmet-mask --method texture`, D-107, D-108,
  `pipelines/2-masks/helmet-mask`). The old colour method masked 38 % of an Alsace frame because the grey path stays
  at the same image position and looks static. Against hand-drawn masks the texture method scores IoU 0.900 there and
  0.935 on a Berlin scene (R-187).
- The helmet does not move in the image. Its vertical shift has a std of 0.21 px (Alsace) and 0.96 px (Berlin), so one
  static mask is enough (R-185). The per-frame offsets of 35 to 45 px that the old tool wrote were not helmet motion (R-185).
- The static mask misses the moving parts of the rig: 2 to 4 % of the rig pixels (passenger, strap) (R-187, R-192).
  Temporal stability cannot tell them from the world, because path edges and paving also look stable at small shifts
  (R-194, D-112).
- Parts that move with the camera are masked by object class, only for the renderer
  (`pipelines/2-masks/segment/rig_zone_mask.py`, D-113, D-114). It takes Vistas rig-class pixels (person-like classes,
  ego vehicle, and the car, boat and mount labels the strap receives) in a 450 px zone above the static mask. It
  never masks road, sidewalk, curb or marking pixels. IoU against hand masks rose to 0.93 to 0.94 (R-196).
  Components larger than 250000 px are dropped so that a passing car is not masked (D-114, R-197).
- Do not give these masks to COLMAP. With them, one 291-frame section registered only 199 frames (geometric sky cut)
  or collapsed (Vistas sky mask). The default stays the static mask plus the sky cut (R-201, D-116).
- Person masks for a walked capture come from `pipelines/2-masks/segment/person_mask.py` (D-117). Run
  `segment_frames.py` at pitch 35 and at pitch 70 so that the area below the camera is labelled. The photographer
  below a selfie stick is not caught by the static mask, which covered only 2.8 % of those frames (R-206, R-207).
- Segmentation is Mask2Former trained on Mapillary Vistas, run on eight pinhole views per frame (D-096). It takes about
  2.6 to 3.3 s per frame on Apple Silicon and under 1.4 GB (R-123, R-197, R-199). The default is now five views at half
  precision (D-155), about 1.2 s per frame; in a full render 0.7 % of the pixels changed visibly (R-266).
- Vehicles and persons are excluded from the ground image by label, per frame. Car fragments vanish, and the footprints
  stay as holes (R-130, D-099). A separate layer keeps the parked cars (`pipelines/4-ground/car_layer.py`, R-131); for
  counting them see [Parked cars](#parked-cars).

## Ground rendering

- The renderer projects full-resolution frames onto a flat ground one camera height below each camera
  (`pipelines/4-ground/render_ground_ortho.py`). The nearest frame wins, so the centre of the strip stays sharp. It
  filled 95 to 97 % of a 4 m strip at 2 cm (R-085, R-088, D-064).
- A median over many frames is blurry. It is clean only with about six frames per pixel, and two frames give ghosts
  (R-092, R-099). Far frames see the ground flat and coarse. Using frames between 1.5 m and 4 m from a ground cell,
  and the nearest frame always, kept 65 % instead of 40 % of the fine texture (R-115, R-118, D-093). The lower
  limit drops the photographer's own shadow (R-118).
- Use a flat ground, not an external terrain model. IGN LiDAR terrain made neighbouring frames agree 15 to 20 % better
  by the numbers, but renders looked blurrier and the method needs country-specific data. On a cliff path the render
  was unusable (R-208, R-211, D-119). Monocular depth as a ground model changed nothing (R-109, D-090).
- Range limits fill gaps without making rays. A wide range (15 m) fills open ground and turns walls into radial rays.
  `--wall-range 6` limits pixels that are not ground to 6 m from the camera. It removed the rays and kept the
  area (6662 m² against 4423 m² near and 11129 m² wide) (R-213, D-120). The Alsace route used
  `--strip 10 --max-range 12 --wall-range 6` (R-214).
- Frames are co-registered to each other before blending (`pipelines/4-ground/coregister_frames.py`). Optical flow on the
  ground gives a shift per frame, two rounds. Neighbouring frames were 12.2 cm apart and kerb jumps fell from
  5.07 to 2.52 per 10 m (R-146, R-147, R-159, D-098). On the long route the pair shift fell from 6.8 to 4.7 cm
  over about 3700 pairs (R-214).
- With optical flow: shift only, not rotation. A rotation per frame made kerb jumps worse (5.26 per 10 m) (R-149). The
  shifts are not written back into the camera poses, because corrected poses fit the image features worse (R-164, D-098).
- Photos about 5 m apart need another method. The flow is noise there (R-276). `--method verified` compares patterns in
  blocks, solves shift, heading, height and tilt of all photos together, and keeps a correction only if blocks it did not
  use agree (D-161). Steps at kerbs and markings fell from 0.20 to 0.11 m and from 0.16 to 0.10 m (R-278). Where photos have
  many neighbours, "corrected" says little about a single photo: 45 % also pass with pairs displaced on purpose (R-282).
- The steps that remain at 5 m spacing sit mostly at kerbs and point to local ground height, about 7 cm (R-283, one model).
  Solving for it from the photos did not hold on another model and is dropped (R-298, D-176).
- At 5 cm per cell, average 3 x 3 points of the photo (`--samples 3`, D-163). One point per cell gives speckled asphalt;
  three halve the speckle near the camera, joints of paving appear, and edges get at most 0.8 cm wider (R-281).
- Blend in two bands. Low frequencies come from several frames, detail from the nearest. Brightness patches at frame
  seams get softer and geometry does not change (R-163, D-099). A smooth gain field per frame already removed most
  patches (R-106, D-088).
- The standard product is `pipelines/scene_ground.sh`: segmentation labels, vehicles and persons excluded, two
  co-registration rounds, two-band blend, tiles, merge (D-099).
- Judge a render by the disagreement map and the alignment score, not by one number (D-088, D-092). Both only measure
  how well frames agree with each other.
- The rider's own shadow can be predicted from capture time, GPS and heading (R-270). Where a frame shows it, other frames are
  preferred (`pipelines/4-ground/own_shadow.py`, D-160). Most dark wedges on the carriageway vanish, a few small ones stay (R-272).

## Memory and disk

- Every heavy command runs under `pipelines/common/guarded_run.sh`. It watches process memory, reclaimable system
  memory, swap growth and free disk every 5 s, and keeps the Mac awake (D-068, D-073). A per-process limit is not
  enough: a 15.5 GB COLMAP run rebooted the machine (R-083).
- Tile memory scales with tile area, not frame count. `scene_ground.sh` renders square tiles of `TILE_M` metres (50) on the
  pixel grid of the whole scene, so a long diagonal route needs no special handling: scene-nord peaked at 1.9 GB per tile.
  Strips of 39 x 689 m on a 630 x 690 m route peaked at 8 GB (R-214). Tiles need a margin of 2 m, or local gains differ at
  the edge (R-219), and must start on whole pixels, or each one sits up to 0.7 px off (R-220).
- Merging tiles must stream. At 2 cm one raster would need over 4 GB in memory. `merge_tiles.py` uses
  `gdalbuildvrt` and `gdal_translate` for large mosaics (R-214).
- The whole 2.17 km route as a 2 cm ground image takes 1 h on a 24 GB Apple Silicon Mac, down from 4 h 40 min (R-214,
  R-222). The COG is 32,070 x 35,090 px, 38 MB as JPEG. `JOBS=3` takes 36 min on the route with identical pixels (R-228). Co-registration needs about 2.2 GB of temporary patches on the route, on top of the 1.1 GB output.
- Swap can jump by 6 GB within 5 s and take the disk with it, too fast for a 5 s watchdog (R-224). Leave room.
- Large outputs go to external storage, with a symlink from the scene folder. The Mac had 12 to 15 GB free (R-214).
  Deleted data stays on the disk in local Time Machine snapshots until macOS releases them, so `df` can lag by hours.
  The guard stops a run when free disk falls below its limit: 13 GB free stopped a segmentation run at a 15 GB limit
  (R-188).
- Other apps take memory too. Browsers, Docker and dev servers pushed swap use to 10.7 of 11.3 GB and stopped runs
  that held under 3 GB themselves (R-144, R-161).
- Ingest: ffmpeg with default threads peaked at 9 GB, and at 1.5 GB after the thread count was reduced (R-181). The ingest writes ERP frames
  at 5376 px width by default (D-106).

## Accuracy

- Width against a tape. On a 3.95 to 3.98 m path the ground image measured 3.82 m by hand in the viewer. That is 13 to
  16 cm, or 3 to 4 % short (R-191, R-214). The reference is a phone measure app, not a steel tape (R-191).
- An earlier hand measurement over a clean 10 m stretch gave a median of 3.84 m (R-191). An automatic width from a
  colour classifier gave 3.59 m and 3.48 m. Treat the automatic value as crude (R-202, R-214).
- Seams shift a path by about 1 m between two passes where the poses disagree, and a passenger's helmet left red
  blobs before it was masked for the renderer. Those places gave widths of 1.3 to 3.5 m (R-191, D-115).
- Absolute position is GPS level. The reconstruction is placed by a similarity to GPS, whose residual is 0.5 to
  3.2 m on the Alsace data (R-200). The result is not surveyed.
- Where a reference exists, you can register to it. In Berlin the kerb lines of the 2014 street survey served as
  reference (`pipelines/evaluate/kerb_reference.py`, `register_to_reference.py`). One similarity fitted to the kerbs
  was a scale of 0.99617, a rotation of 0.216 deg and a shift of (0.54, -0.37) m. In held-out 30 m blocks the kerbs
  then lay at a median of 3.2 to 19.4 cm (R-151). The survey covers only the public street (R-132).
- An official orthophoto is a reference almost everywhere. One shift per model is not enough: in a model of 1.4 km the
  needed shift grew from 0.6 to 2.8 m, because GPS drifts along the ride (R-277). `align_models.py --reference-field` matches
  all ground texture and lays a smooth displacement over the model, with a trust value per place (D-162).
- What the field reaches: in seven sections 82 % of the area is trusted, in three others 46 %, mostly for lack of texture
  that both images show. Markings that were held out moved from 0.38 to 0.22 m (median, most of them in one section).
  Places without evidence of their own are good to about 0.6 to 1 m (R-280). All of this is relative to the orthophoto.
- Internal measures are not accuracy. Frame agreement, kerb wobble and GPS residual agreed with each other while an
  output was still unmeasured (D-046). Measure a known width or distance on every new kind of capture.
- No result has a surveyed reference. There is one width comparison against a phone-measured distance, one registration
  against kerb lines in Berlin, and the fit of the Lörrach sections to an official orthophoto (R-280).

## Traffic signs

- The models find and name signs well enough; most errors come from placing them. In a random sample 68 of 70 signs were
  real, 5 stood in the wrong place and 5 more were unclear (R-294, judged by an agent). 82 of 87 readable signs within
  about 20 m of 62 photos were in the layer before the ghost rule (R-284).
- The main error is a ghost: rays to two distant signs cross where no sign stands (R-284). Near photos that show nothing
  and signs of the same class behind the place give it away. Size alone does not, it also hits real signs (D-172).
- A sign is as good as the mosaic next to it: about 0.25 m where the section has a displacement field, 1.4 m where not
  (estimated, R-295). The rays themselves repeat to 0.05 m.
- One layer for the whole survey (`pipelines/signs/locate_v2.py`) leaves fewer duplicates than merged layers per section: 1
  instead of 31 suspicious pairs closer than 1.5 m (R-263).

## Parked cars

An optional step, [`pipelines/cars`](../pipelines/cars/README.md), draws one footprint per parked car. It helps a person who
counts and does not replace them (D-185).

- In long and perpendicular rows, separate the cars in the photo, not on the ground. Compared with the human count on the same
  sides (R-313, side views of 170° and RF-DETR-Seg Large, Apache 2.0):

  | Street sides | Method | Within ±1, sides with 3+ cars | Summed error (WAPE) | False cars per empty side |
  |---|---|---|---|---|
  | 58 new edges, 21 sides with 3+ cars | separated in the photo | 90 % | 48 % | 0.53 |
  | | ground raster | 86 % | 37 % | 0.28 |
  | 11 edges with long rows, used for tuning, 14 sides with 3+ | separated in the photo | 57 % | 29 % | 3.40 |
  | | ground raster | 21 % | 71 % | 2.40 |

  On quiet streets no gain is proven: 21 sides cannot rank 90 against 86 %, and the raster had the smaller summed error and
  fewer false cars. Most false cars were real ones on private ground. Single footprints are the other reason for this way: the
  raster does not tell touching cars apart.
- Show one visit per street. Cars of several days lie on top of each other (D-187).
- Two detections in one photo are two cars, however close their fits are (R-314).
- Check for completeness, not only for correctness: a sample of the cars that were found said nothing about a car park whose
  photos had been left out (R-315 corrects R-314).
- Weak points: driving cars, vans and campers, cars above or below the street (R-315). Footprint positions have not been
  measured against anything outside the photos.
