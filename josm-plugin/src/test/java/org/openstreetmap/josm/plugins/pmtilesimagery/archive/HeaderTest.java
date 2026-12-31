// License: GPL. For details, see LICENSE file.
package org.openstreetmap.josm.plugins.pmtilesimagery.archive;

import static org.junit.jupiter.api.Assertions.assertEquals;
import static org.junit.jupiter.api.Assertions.assertFalse;
import static org.junit.jupiter.api.Assertions.assertThrows;
import static org.junit.jupiter.api.Assertions.assertTrue;

import java.nio.file.Files;

import org.junit.jupiter.api.Test;

class HeaderTest {
    private static byte[] raster() throws Exception {
        return Files.readAllBytes(TestReaders.fixture("raster.pmtiles"));
    }

    @Test
    void readsZoomsAreaAndType() throws Exception {
        final Header header = Header.parse(raster());
        assertEquals(10, header.minZoom());
        assertEquals(15, header.maxZoom());
        assertEquals(TileType.WEBP, header.tileType());
        assertTrue(header.hasBounds());
        assertEquals(7.639, header.minLon(), 1e-9);
        assertEquals(47.593, header.minLat(), 1e-9);
        assertEquals(7.709, header.maxLon(), 1e-9);
        assertEquals(47.648, header.maxLat(), 1e-9);
    }

    @Test
    void vectorTilesAreNoImages() throws Exception {
        final Header header = Header.parse(Files.readAllBytes(TestReaders.fixture("vector.pmtiles")));
        assertEquals(TileType.MVT, header.tileType());
        assertFalse(header.tileType().isImage());
    }

    @Test
    void otherFilesAreRefused() throws Exception {
        final byte[] oldVersion = raster();
        oldVersion[7] = 2;
        assertTrue(assertThrows(PmtilesException.class, () -> Header.parse(oldVersion)).getMessage().contains("version 2"));
        assertThrows(PmtilesException.class, () -> Header.parse("<html>Not found</html>".getBytes()));
        assertThrows(PmtilesException.class, () -> Header.parse(new byte[0]));
        final byte[] zooms = raster();
        zooms[100] = 20;
        assertThrows(PmtilesException.class, () -> Header.parse(zooms));
    }

    @Test
    void unknownTileTypesAreUnknown() throws Exception {
        final byte[] future = raster();
        future[99] = (byte) 200;
        assertEquals(TileType.UNKNOWN, Header.parse(future).tileType());
    }
}
