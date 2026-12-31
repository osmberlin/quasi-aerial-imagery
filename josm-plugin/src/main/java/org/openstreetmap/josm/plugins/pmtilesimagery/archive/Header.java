// License: GPL. For details, see LICENSE file.
package org.openstreetmap.josm.plugins.pmtilesimagery.archive;

import static org.openstreetmap.josm.tools.I18n.tr;

import java.nio.ByteBuffer;
import java.nio.ByteOrder;
import java.nio.charset.StandardCharsets;

/**
 * The first 127 bytes of an archive.
 * See <a href="https://github.com/protomaps/PMTiles/blob/main/spec/v3/spec.md">the specification, version 3</a>.
 * @param rootOffset position of the root directory
 * @param rootLength its length
 * @param metadataOffset position of the JSON metadata
 * @param metadataLength its length
 * @param leafOffset position of the leaf directories
 * @param tileOffset position of the tiles
 * @param internalCompression how directories and metadata are compressed
 * @param tileCompression how the tiles are compressed
 * @param tileType the format of the tiles
 * @param minZoom the lowest zoom with tiles
 * @param maxZoom the highest zoom with tiles
 * @param minLon west edge
 * @param minLat south edge
 * @param maxLon east edge
 * @param maxLat north edge
 */
public record Header(long rootOffset, long rootLength, long metadataOffset, long metadataLength, long leafOffset,
        long tileOffset, int internalCompression, int tileCompression, TileType tileType, int minZoom, int maxZoom,
        double minLon, double minLat, double maxLon, double maxLat) {
    /** The length of the header */
    static final int LENGTH = 127;
    private static final String MAGIC = "PMTiles";
    private static final int VERSION = 3;
    private static final int MAX_ZOOM = 30;

    static Header parse(byte[] bytes) throws PmtilesException {
        if (bytes.length < LENGTH || !MAGIC.equals(new String(bytes, 0, MAGIC.length(), StandardCharsets.US_ASCII))) {
            throw new PmtilesException(tr("This is not a PMTiles file."));
        }
        if (bytes[7] != VERSION) {
            throw new PmtilesException(tr("This PMTiles file has version {0}. Only version {1} can be read.",
                    bytes[7], VERSION));
        }
        final ByteBuffer in = ByteBuffer.wrap(bytes).order(ByteOrder.LITTLE_ENDIAN);
        final Header header = new Header(in.getLong(8), in.getLong(16), in.getLong(24), in.getLong(32), in.getLong(40),
                in.getLong(56), in.get(97), in.get(98), TileType.of(in.get(99) & 0xff), in.get(100), in.get(101),
                degrees(in, 102), degrees(in, 106), degrees(in, 110), degrees(in, 114));
        if (header.minZoom < 0 || header.maxZoom > MAX_ZOOM || header.minZoom > header.maxZoom) {
            throw new PmtilesException(tr("The PMTiles file is damaged."));
        }
        return header;
    }

    private static double degrees(ByteBuffer in, int position) {
        return in.getInt(position) / 1e7;
    }

    /** @return whether the header names an area */
    public boolean hasBounds() {
        return minLon < maxLon && minLat < maxLat && minLon >= -180 && maxLon <= 180 && minLat >= -90 && maxLat <= 90;
    }
}
