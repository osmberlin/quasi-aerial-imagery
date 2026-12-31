# Can JOSM show raster PMTiles?

Checked on 2026-12-31 with JOSM 19700 (stable) and 19613, the plugins `pmtiles` 36503 and `ImageIO` 36483, and the file `loerrach_5cm.pmtiles` (WebP, 512 px, zoom 10 to 20). In short: a plugin is meant to, but it fails.

| | Vector (MVT) | Raster |
| --- | --- | --- |
| JOSM core | no PMTiles; MVT from a tile address only | no |
| Plugin `pmtiles`, web address | made for it (*File > Open Location…*), not tried | **fails** |
| Plugin `pmtiles`, local file | opens our made-up file without an error; it has no shapes, so none were seen | **fails** |
| Plugin `mapwithai` | as a data source ([diary](https://www.openstreetmap.org/user/vorpalblade/diary/402377)), not tried | not tried; needs the plugin `pmtiles` |

- **Core**: a code search for "pmtiles" in [JOSM/josm](https://github.com/JOSM/josm) finds nothing. The wish, [ticket 22691](https://josm.openstreetmap.de/ticket/22691), was closed with the plugin.
- **Why the plugin fails, and how to fix it**: [issue-pmtiles-raster-layers.md](issue-pmtiles-raster-layers.md). Seen in both versions, with the web address in 19700 and the local file in both.
- **WebP**: Java has no reader. The plugin [`ImageIO`](https://github.com/JOSM/josm-plugins/tree/master/ImageIO) adds one (TwelveMonkeys) after ticking it in *Preferences > Imagery > ImageIO*. Without it WebP layers fail silently ([ticket 24106](https://josm.openstreetmap.de/ticket/24106), closed as "wontfix").
- **`mbtiles`** reads local MBTiles files only.

## Decision

A small plugin of its own instead of a fork of `pmtiles`. Most of the wanted behaviour (JOSM's HTTP client and cache, replaced files, the order of the layers, messages, WebP without a second plugin) touches nearly every class of its image part, while the vector part would only be carried along.

The crash alone has a small fix, and the plugin is partly maintained: see [the issue draft](issue-pmtiles-raster-layers.md). Not reported yet. Once it is fixed there, this plugin may no longer be needed.
