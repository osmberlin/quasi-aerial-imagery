# PMTiles imagery in JOSM

A small plugin that shows a raster [PMTiles](https://docs.protomaps.com/pmtiles/) file, such as the one [`survey_tiles.py`](../pipelines/5-export/survey_tiles.py) makes, as an imagery layer in [JOSM](https://josm.openstreetmap.de/). Only the streets are covered and the rest is see-through, so other imagery shows behind.

It is not in JOSM's plugin list: download one file and put it into a folder.

## Install

Needs JOSM 19613 or newer.

1. **Download [pmtiles-imagery.jar](https://github.com/osmberlin/quasi-aerial-imagery/raw/main/josm-plugin/pmtiles-imagery.jar)**. When the browser warns about the file type, choose to keep it.
2. **Move it into JOSM's plugin folder.** Create the folder if it does not exist.

   | System | Folder |
   | --- | --- |
   | macOS | `~/Library/JOSM/plugins` (Finder: *Go > Go to Folder…*) |
   | Windows | `%APPDATA%\JOSM\plugins` |
   | Linux | `~/.local/share/JOSM/plugins` |

3. **Switch it on**: in JOSM open *Preferences > Plugins*, search for `pmtiles-imagery`, tick it, press *OK*. A restart is not needed.

To update, replace the file and restart JOSM. To remove it, untick it and delete the file.

## Use

*Imagery > PMTiles imagery…*: enter `https://….pmtiles` or choose a file. *File > Open…* works too.

- **Name, zooms and area** come from the file. Past the last zoom the images are enlarged.
- **Other imagery** goes behind the layer, also when it is added later. A second PMTiles layer goes in front of the first.
- **Offset, opacity, filters** work as for any imagery layer, and sessions keep them.
- **A replaced file** under the same address is noticed, and the new images are loaded.

| Tiles | |
| --- | --- |
| WebP, PNG, JPEG | yes. The WebP reader is in the plugin. |
| AVIF | no, Java has no reader. |
| Vector (MVT, MLT) | no. JOSM's plugin `pmtiles` is made for MVT. |

The web server must support range requests.

## Why not JOSM's own plugin `pmtiles`?

It is meant to show images too, but fails in JOSM 19613 and 19700: [docs/research.md](docs/research.md).

## Develop

Only Docker is needed, no Java on the computer.

```bash
scripts/gradle.sh build
```

This compiles against JOSM 19613, runs the tests, and writes `pmtiles-imagery.jar` next to this file. Commit it together with the change.

```bash
scripts/josm.sh start ~/folder/with/pmtiles
```

This starts a separate JOSM with the plugin in a container. It is shown at http://localhost:6080/vnc.html, and the folder is `/data` there.

- `archive/`: reading the file (header, directories, tiles, HTTP and disk). Knows nothing about layers.
- `layer/`: the imagery layer. Queue, cache and drawing are JOSM's; only the source of a tile is ours.
- `session/`: saving and loading sessions.
- `scripts/make-fixtures.py` writes the made-up archives of the tests (no photos).

## License

Other than the rest of this repository: [GPL v2](LICENSE) or later, as JOSM. The jar contains the WebP reader of [TwelveMonkeys ImageIO](https://github.com/haraldk/TwelveMonkeys), [BSD 3-Clause](docs/licenses/TwelveMonkeys-LICENSE.txt). Claude Opus 5.6 wrote the code.
