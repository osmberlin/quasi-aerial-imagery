// License: GPL. For details, see LICENSE file.
package org.openstreetmap.josm.plugins.pmtilesimagery.archive;

import static org.junit.jupiter.api.Assertions.assertEquals;
import static org.junit.jupiter.api.Assertions.assertThrows;

import java.util.HashSet;
import java.util.Set;

import org.junit.jupiter.api.Test;
import org.junit.jupiter.params.ParameterizedTest;
import org.junit.jupiter.params.provider.CsvSource;

class TileIdTest {
    /** From the specification and the tests of the reference implementation */
    @ParameterizedTest
    @CsvSource({"0,0,0,0", "1,0,0,1", "1,0,1,2", "1,1,1,3", "1,1,0,4", "2,0,0,5", "12,3423,1763,19078479"})
    void knownNumbers(int zoom, int x, int y, long id) {
        assertEquals(id, TileId.of(zoom, x, y));
    }

    @Test
    void eachTileOfAZoomHasItsOwnNumber() {
        final Set<Long> ids = new HashSet<>();
        for (int x = 0; x < 64; x++) {
            for (int y = 0; y < 64; y++) {
                ids.add(TileId.of(6, x, y));
            }
        }
        assertEquals(4096, ids.size());
        assertEquals(1365L, ids.stream().min(Long::compare).orElseThrow());
        assertEquals(1365L + 4095, ids.stream().max(Long::compare).orElseThrow());
    }

    @Test
    void tilesOutsideTheGridAreRefused() {
        assertThrows(IllegalArgumentException.class, () -> TileId.of(3, 8, 0));
        assertThrows(IllegalArgumentException.class, () -> TileId.of(3, 0, -1));
    }
}
