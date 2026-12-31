> Written by Claude Opus 5.6 (effort: medium) on behalf of @tordans.

# JOSM plugin `pmtiles`: raster archives do not show ("URI is not absolute")

Not reported yet (2026-12-31). Where it would go: a [new ticket](https://josm.openstreetmap.de/newticket) for the component *Plugin pmtiles*, type *defect*, `[PATCH]` in the title. Source: [josm-plugins/pmtiles](https://github.com/JOSM/josm-plugins/tree/master/pmtiles), read at `5cdebb5` (2026-12-29).

## What is broken

A raster PMTiles file does not show. The layer is listed, but the map stays black, and with a file JOSM offers to disable the plugin.

**To reproduce:** *File > Open…* with a raster `.pmtiles` file, or *File > Open Location…* with its web address.

| `pmtiles` 36503 | JOSM 19613 | JOSM 19700 |
| --- | --- | --- |
| Local file | fails | fails |
| Web address | not tried | fails |

Tested with one file: WebP, 512 px, zoom 10 to 20.

```
java.lang.IllegalArgumentException: URI is not absolute
```

**Cause:** `PMTilesImageryInfo` sets an empty URL on purpose, so that the vector layer does not try to read a JSON from it. For an image layer, JOSM's `AbstractTileSourceLayer.initTileSource` does this:

```java
if (tileSource.getBaseUrl() != null && "file".equalsIgnoreCase(new URI(tileSource.getBaseUrl()).toURL().getProtocol())) {
```

The empty string is not null, `toURL()` throws `IllegalArgumentException` for it, and only `URISyntaxException` and `MalformedURLException` are caught.

## How to fix it

In `PMTilesImageSource`:

```java
@Override
public String getBaseUrl() {
    // There is no URL per tile. An empty one makes initTileSource throw "URI is not absolute"
    return null;
}
```

**Tried:** with this change the local file shows in JOSM 19700. **Not tried:** the web address, JOSM 19613, and vector files with the patched plugin (the change is in the image source only).

WebP also needs JOSM's plugin `ImageIO`, with WebP ticked in *Preferences > Imagery > ImageIO*. Without it the map stays black and no error is shown. That is known: [ticket 24106](https://josm.openstreetmap.de/ticket/24106), closed as "wontfix".

## Smaller things, from reading the source only

None of these was measured, and none is needed for the fix. The last three are in `lib/PMTiles.java`.

- **A replaced file keeps its old images.** The cache key in `PMTileJob` is the address and the tile number, without anything that names the state of the file (ETag, time or size).
- **Only one leaf directory is kept** (`DirectoryCache`). A view that spans two leaves can read them again and again.
- **A server without range requests is not noticed.** `getInputStream` accepts status 200, so the start of the whole file is taken for the requested part. Expecting 206 would allow a clear message.
- **JOSM's proxy and certificate settings may not apply**: each request makes a new `java.net.http.HttpClient` instead of using JOSM's own `HttpClient`.
- **zstd cannot work**: `ZSTD` is read with `InflaterInputStream`, which is for deflate.

## Is the plugin maintained?

Partly, so a ticket with a patch has a chance. The author's last commit to the plugins is from May 2025. JOSM's maintainers keep the plugin translated, and took a patch from outside within a day in January 2026 ([ticket 24600](https://josm.openstreetmap.de/ticket/24600)).

## What it means for us

Once this is fixed, `pmtiles` with `ImageIO` may be enough, and [our plugin](../README.md) could go. What ours has beyond that: WebP without a second plugin, clear messages, and replaced files are noticed.
