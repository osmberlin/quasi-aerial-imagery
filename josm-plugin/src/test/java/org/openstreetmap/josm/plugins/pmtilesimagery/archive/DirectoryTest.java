// License: GPL. For details, see LICENSE file.
package org.openstreetmap.josm.plugins.pmtilesimagery.archive;

import static org.junit.jupiter.api.Assertions.assertEquals;
import static org.junit.jupiter.api.Assertions.assertNull;
import static org.junit.jupiter.api.Assertions.assertThrows;

import org.junit.jupiter.api.Test;

class DirectoryTest {
    /** Tiles 5 to 7 are one image, then 8, then a leaf from 300 on; the offsets of 8 and the leaf: behind, and 10 */
    private static final byte[] BYTES = {3, 5, 3, (byte) 0xa4, 2, 3, 1, 0, 20, 30, 40, 1, 0, 11};

    @Test
    void findsRunsAndLeaves() throws Exception {
        final Directory directory = Directory.parse(BYTES);
        assertNull(directory.find(4));
        for (int id = 5; id < 8; id++) {
            assertEquals(new Directory.Entry(0, 20, false), directory.find(id));
        }
        assertEquals(new Directory.Entry(20, 30, false), directory.find(8));
        assertNull(directory.find(9));
        assertNull(directory.find(299));
        assertEquals(new Directory.Entry(10, 40, true), directory.find(300));
        assertEquals(new Directory.Entry(10, 40, true), directory.find(1_000_000));
    }

    @Test
    void damagedDirectoriesAreRefused() {
        assertThrows(PmtilesException.class, () -> Directory.parse(new byte[0]));
        assertThrows(PmtilesException.class, () -> Directory.parse(new byte[] {0}));
        assertThrows(PmtilesException.class, () -> Directory.parse(new byte[] {2, 1, 1, 1, 1, 1}));
        // says it has very many entries
        assertThrows(PmtilesException.class, () -> Directory.parse(new byte[] {-1, -1, -1, 127, 1, 1, 1, 1}));
    }
}
