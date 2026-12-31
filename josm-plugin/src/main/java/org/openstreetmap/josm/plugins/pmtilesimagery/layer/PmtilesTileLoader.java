// License: GPL. For details, see LICENSE file.
package org.openstreetmap.josm.plugins.pmtilesimagery.layer;

import org.apache.commons.jcs3.access.behavior.ICacheAccess;
import org.openstreetmap.gui.jmapviewer.Tile;
import org.openstreetmap.gui.jmapviewer.interfaces.TileJob;
import org.openstreetmap.gui.jmapviewer.interfaces.TileLoaderListener;
import org.openstreetmap.josm.data.cache.BufferedImageCacheEntry;
import org.openstreetmap.josm.data.imagery.TMSCachedTileLoader;
import org.openstreetmap.josm.data.imagery.TileJobOptions;
import org.openstreetmap.josm.plugins.pmtilesimagery.archive.PmtilesArchive;

/** JOSM's tile loader with its queue and cache; only the tile itself comes out of an archive. */
class PmtilesTileLoader extends TMSCachedTileLoader {
    private final PmtilesArchive archive;

    PmtilesTileLoader(TileLoaderListener listener, ICacheAccess<String, BufferedImageCacheEntry> cache,
            TileJobOptions options, PmtilesArchive archive) {
        super(listener, cache, options);
        this.archive = archive;
        // one per layer: JOSM shuts it down when the layer is removed. As many threads as JOSM opens to one server
        setDownloadExecutor(getNewThreadPoolExecutor("PMTiles-downloader-%d", HOST_LIMIT.get()));
    }

    @Override
    public TileJob createTileLoaderJob(Tile tile) {
        return new PmtilesTileJob(listener, tile, cache, options, getDownloadExecutor(), archive);
    }
}
