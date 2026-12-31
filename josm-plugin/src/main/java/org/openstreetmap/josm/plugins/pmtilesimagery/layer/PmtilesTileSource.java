// License: GPL. For details, see LICENSE file.
package org.openstreetmap.josm.plugins.pmtilesimagery.layer;

import org.openstreetmap.gui.jmapviewer.tilesources.TMSTileSource;

/** The grid of the tiles: the usual one, with the zooms and the tile size of the archive. */
class PmtilesTileSource extends TMSTileSource {
    private final ArchiveInfo info;

    PmtilesTileSource(ArchiveInfo info) {
        super(info);
        this.info = info;
        info.setAttribution(this);
    }

    String getAddress() {
        return info.getAddress().toString();
    }

    @Override
    public int getMinZoom() {
        return info.getArchive().getHeader().minZoom();
    }

    @Override
    public int getMaxZoom() {
        return info.getArchive().getHeader().maxZoom();
    }

    /** Null for a local file: for a file address JOSM would put its own loader for folders of tiles in place of ours */
    @Override
    public String getBaseUrl() {
        return "file".equalsIgnoreCase(info.getAddress().getScheme()) ? null : getAddress();
    }

    /** With the state of the file: a tile kept from an older file is not shown for the new one */
    @Override
    public String getTileId(int zoom, int x, int y) {
        return getAddress() + '#' + info.getArchive().getTag() + '/' + zoom + '/' + x + '/' + y;
    }

    /** Only a name for the tile, in the log and in the information about a tile. Nobody requests it. */
    @Override
    public String getTileUrl(int zoom, int x, int y) {
        return getTileId(zoom, x, y);
    }
}
