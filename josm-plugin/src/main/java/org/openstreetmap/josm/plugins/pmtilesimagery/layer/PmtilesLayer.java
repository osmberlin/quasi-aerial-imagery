// License: GPL. For details, see LICENSE file.
package org.openstreetmap.josm.plugins.pmtilesimagery.layer;

import static org.openstreetmap.josm.tools.I18n.tr;

import java.util.Collection;
import java.util.List;
import java.util.Map;
import java.util.concurrent.TimeUnit;

import org.openstreetmap.gui.jmapviewer.interfaces.TileLoader;
import org.openstreetmap.josm.data.imagery.TMSCachedTileLoader;
import org.openstreetmap.josm.data.imagery.TileJobOptions;
import org.openstreetmap.josm.data.imagery.TileLoaderFactory;
import org.openstreetmap.josm.gui.Notification;
import org.openstreetmap.josm.gui.layer.AbstractCachedTileSourceLayer;
import org.openstreetmap.josm.gui.layer.LayerPositionStrategy;
import org.openstreetmap.josm.gui.util.GuiHelper;

/** An imagery layer from a PMTiles archive. Offset, opacity, filters and zoom come from JOSM's imagery layers. */
public final class PmtilesLayer extends AbstractCachedTileSourceLayer<PmtilesTileSource> {
    private static final String CACHE_NAME = "PMTILES_IMAGERY";
    private static final int TIMEOUT = (int) TimeUnit.SECONDS.toMillis(30);

    private final ArchiveInfo archiveInfo;

    /** @param info an open archive */
    public PmtilesLayer(ArchiveInfo info) {
        super(info);
        archiveInfo = info;
        // the images are see-through in places: other imagery that is added later goes behind this layer
        setBackgroundLayer(false);
        info.getArchive().setChangeListener(() -> {
            final boolean fits = info.stillFits();
            GuiHelper.runInEDT(() -> archiveChanged(fits));
        });
    }

    private void archiveChanged(boolean fits) {
        archiveInfo.takeZoomsAndArea();
        // a zoom the new file does not have would stay when the automatic zoom is off
        setZoomLevel(Math.max(archiveInfo.getMinZoom(), Math.min(archiveInfo.getMaxZoom(), getZoomLevel())));
        if (tileCache != null) {
            tileCache.clear();
            invalidate();
        }
        new Notification(fits
                ? tr("{0}: the PMTiles file was replaced, the new images are loaded.", getName())
                : tr("{0}: the PMTiles file was replaced by one of another kind. Remove the layer and open the file again.",
                        getName())).show();
    }

    /** JOSM would write a file for a WMS layer, which cannot show this address. Sessions do not ask for this. */
    @Override
    public boolean isSavable() {
        return false;
    }

    /** Below the data, above the background imagery and the PMTiles layers so far. Sessions rely on this order. */
    @Override
    public LayerPositionStrategy getDefaultLayerPosition() {
        return LayerPositionStrategy.inFrontOfFirst(layer -> layer.isBackgroundLayer() || layer instanceof PmtilesLayer);
    }

    @Override
    protected PmtilesTileSource getTileSource() {
        return new PmtilesTileSource(archiveInfo);
    }

    @Override
    protected TileLoaderFactory getTileLoaderFactory() {
        return (listener, headers, minimumExpiry) -> new PmtilesTileLoader(listener, getCache(CACHE_NAME),
                new TileJobOptions(TIMEOUT, TIMEOUT, Map.of(), minimumExpiry), archiveInfo.getArchive());
    }

    @Override
    protected Class<? extends TileLoader> getTileLoaderClass() {
        return TMSCachedTileLoader.class;
    }

    @Override
    protected String getCacheName() {
        return CACHE_NAME;
    }

    @Override
    public Collection<String> getNativeProjections() {
        return List.of("EPSG:3857");
    }

    @Override
    public ArchiveInfo getInfo() {
        return archiveInfo;
    }
}
