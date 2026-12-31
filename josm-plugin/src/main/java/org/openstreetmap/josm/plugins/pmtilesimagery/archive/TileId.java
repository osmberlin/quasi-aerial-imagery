// License: GPL. For details, see LICENSE file.
package org.openstreetmap.josm.plugins.pmtilesimagery.archive;

/** The number of a tile in an archive: all tiles of the lower zooms first, then along a Hilbert curve. */
final class TileId {
    private TileId() {
    }

    static long of(int zoom, int x, int y) {
        final long side = 1L << zoom;
        if (zoom < 0 || zoom > 30 || x < 0 || y < 0 || x >= side || y >= side) {
            throw new IllegalArgumentException("No such tile: " + zoom + '/' + x + '/' + y);
        }
        // the zooms before have 1 + 4 + 16 + ... tiles
        long id = (side * side - 1) / 3;
        long column = x;
        long row = y;
        for (long half = side / 2; half > 0; half /= 2) {
            final long right = (column & half) > 0 ? 1 : 0;
            final long lower = (row & half) > 0 ? 1 : 0;
            id += half * half * ((3 * right) ^ lower);
            if (lower == 0) {
                if (right == 1) {
                    column = side - 1 - column;
                    row = side - 1 - row;
                }
                final long swap = column;
                column = row;
                row = swap;
            }
        }
        return id;
    }
}
