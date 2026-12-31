// License: GPL. For details, see LICENSE file.
package org.openstreetmap.josm.plugins.pmtilesimagery.layer;

import java.awt.image.BufferedImage;
import java.io.IOException;
import java.net.URL;
import java.util.concurrent.ThreadPoolExecutor;

import org.apache.commons.jcs3.access.behavior.ICacheAccess;
import org.openstreetmap.gui.jmapviewer.Tile;
import org.openstreetmap.gui.jmapviewer.interfaces.TileLoaderListener;
import org.openstreetmap.josm.data.cache.BufferedImageCacheEntry;
import org.openstreetmap.josm.data.cache.CacheEntryAttributes;
import org.openstreetmap.josm.data.imagery.TMSCachedTileLoaderJob;
import org.openstreetmap.josm.data.imagery.TileJobOptions;
import org.openstreetmap.josm.plugins.pmtilesimagery.archive.ArchiveChangedException;
import org.openstreetmap.josm.plugins.pmtilesimagery.archive.HttpStatusException;
import org.openstreetmap.josm.plugins.pmtilesimagery.archive.PmtilesArchive;
import org.openstreetmap.josm.tools.Logging;

/** Loads one tile: from JOSM's cache, else from the archive. */
class PmtilesTileJob extends TMSCachedTileLoaderJob {
    /** What JOSM itself sets for a failed connection: not tried again on its own */
    private static final int NO_CONNECTION = 599;
    /** Newer versions of JOSM try again after some seconds: the file is being replaced right now */
    private static final int UNAVAILABLE = 503;
    /**
     * Shown where the archive has no tile. An archive leaves out empty tiles, so this is no error, and JOSM must not
     * fill the hole with an enlarged tile of a lower zoom.
     */
    private static final byte[] EMPTY_TILE =
            BufferedImageCacheEntry.pngEncoded(new BufferedImage(1, 1, BufferedImage.TYPE_INT_ARGB)).getContent();

    private final PmtilesArchive archive;
    /** Kept: the archive's state is part of it, and it may change while the job runs. Set by the parent's constructor. */
    private String cacheKey;

    PmtilesTileJob(TileLoaderListener listener, Tile tile, ICacheAccess<String, BufferedImageCacheEntry> cache,
            TileJobOptions options, ThreadPoolExecutor executor, PmtilesArchive archive) {
        super(listener, tile, cache, options, executor);
        this.archive = archive;
    }

    @Override
    public String getCacheKey() {
        if (cacheKey == null) {
            cacheKey = super.getCacheKey();
        }
        return cacheKey;
    }

    /**
     * By this address JOSM recognizes that a tile is already on its way. It is taken from the key, so a tile of a
     * replaced file does not wait for one of the old file.
     */
    @Override
    public URL getUrl() throws IOException {
        final String key = getCacheKey();
        return new URL(key.substring(key.indexOf(((PmtilesTileSource) tile.getTileSource()).getAddress())));
    }

    /** The state of the file is in the key, so what is kept for it stays right */
    @Override
    protected boolean isCacheElementValid() {
        return true;
    }

    @Override
    protected boolean loadObject() {
        attributes = new CacheEntryAttributes();
        try {
            final PmtilesArchive.TileData data = archive.readTile(tile.getZoom(), tile.getXtile(), tile.getYtile());
            cacheData = createCacheEntry(data.bytes() == null ? EMPTY_TILE : data.bytes());
            // an empty tile is found again without a request
            if (data.bytes() != null && archive.isTagReliable() && getCacheKey().contains('#' + data.tag() + '/')) {
                cache.put(getCacheKey(), cacheData, attributes);
            }
            return true;
        } catch (IOException | RuntimeException e) {
            // JOSM would never ask for the tile again after an exception that gets out of here
            Logging.warn("PMTiles: tile {0} cannot be loaded: {1}", tile.getKey(), e.getMessage());
            attributes.setError(e);
            attributes.setException(e);
            attributes.setErrorMessage(e.getMessage());
            attributes.setResponseCode(e instanceof HttpStatusException status ? status.getStatus()
                    : e instanceof ArchiveChangedException ? UNAVAILABLE : NO_CONNECTION);
            return false;
        }
    }

    @Override
    protected String getServerKey() {
        return archive.toString();
    }
}
