# Third-party software, weights and pictograms

Things the pipeline needs and that we did not write. Only this README and `fetch.sh` are in git: the
rest is too large, binary, or under another licence. Fetch it on a new machine with

```bash
third-party/fetch.sh            # everything but `vehicles`
third-party/fetch.sh weights    # one part: max2sphere, weights, icons or vehicles
```

Files that exist are kept. Every weight is checked against its SHA-256.

| Folder | What | Source | Licence | Used by |
|---|---|---|---|---|
| `max2sphere/` | converts GoPro `.360` video to equirectangular frames; built with [our patch](../pipelines/1-ingest/max2sphere/README.md) | [trek-view/max2sphere](https://github.com/trek-view/max2sphere) | see its `LICENSE` | [`1-ingest`](../pipelines/1-ingest/README.md) |
| `panoramax-signs/` | traffic-sign detector and classifiers | Hugging Face, table in [`signs/README.md`](../pipelines/signs/README.md) | etalab-2.0, CC BY-SA 4.0 | [`signs`](../pipelines/signs/README.md) |
| `rf-detr/rf-detr-seg-large.pt` | RF-DETR-Seg Large, finds vehicles as single masks; trained on COCO. SHA-256 `ca7b7c63…cbe6b`, full value in `fetch.sh`; same MD5 as named in the package `rfdetr` 1.14.3. Only for the optional car layer | [roboflow/rf-detr](https://github.com/roboflow/rf-detr), `rf-detr-seg-l-ft.pth` | Apache-2.0 (code and weights) | [`cars`](../pipelines/cars/README.md) |
| `sign-icons/strassenraumkarte/` | sign pictograms | [osmberlin/strassenraumkarte](https://github.com/osmberlin/strassenraumkarte) | see the repository | `signs`, overview map |
| `sign-icons/osm-traffic-sign-tool/` | sign pictograms | [osmberlin/osm-traffic-sign-tool](https://github.com/osmberlin/osm-traffic-sign-tool) | AGPL-3.0 | `signs`, overview map |

Some models that the pipeline downloads by itself are not free for commercial use, above all the Mapillary Vistas labels
(CC BY-NC 4.0): see [the overview](../docs/research/2027-01-01-commercial-use-of-models.md).

Do not run `git clean -x` in this repository: it deletes this content, `.env` and `docs/internal/`.

**Two files cannot be fetched**, because they are not published: the detector `yolo11m_panoramax.pt` and
the table `de_road_signs_mapping.csv` (class name to `DE:` code). `fetch.sh` gets the published detector
`yolo11l_panoramax.pt` instead (run with `SIGN_DETECTOR=yolo11l_panoramax.pt`) and says what is missing.

The pictograms of `osm-traffic-sign-tool` in our own runs came from an unpublished working state; the
published commit in `fetch.sh` differs in about 20 of 300 files.
