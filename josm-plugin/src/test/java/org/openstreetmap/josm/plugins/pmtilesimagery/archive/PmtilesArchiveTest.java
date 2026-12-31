// License: GPL. For details, see LICENSE file.
package org.openstreetmap.josm.plugins.pmtilesimagery.archive;

import static org.junit.jupiter.api.Assertions.assertArrayEquals;
import static org.junit.jupiter.api.Assertions.assertEquals;
import static org.junit.jupiter.api.Assertions.assertNotNull;
import static org.junit.jupiter.api.Assertions.assertNull;
import static org.junit.jupiter.api.Assertions.assertThrows;
import static org.junit.jupiter.api.Assertions.assertTrue;

import java.nio.file.Files;
import java.util.Arrays;
import java.util.List;
import java.util.concurrent.atomic.AtomicInteger;

import org.junit.jupiter.api.Test;
import org.openstreetmap.josm.plugins.pmtilesimagery.archive.TestReaders.Expected;
import org.openstreetmap.josm.plugins.pmtilesimagery.archive.TestReaders.MemoryReader;

class PmtilesArchiveTest {
    private static MemoryReader raster() throws Exception {
        return new MemoryReader(Files.readAllBytes(TestReaders.fixture("raster.pmtiles")));
    }

    @Test
    void findsEachTileAndTheHole() throws Exception {
        final PmtilesArchive archive = new PmtilesArchive(new FileRangeReader(TestReaders.fixture("raster.pmtiles")));
        assertTrue(archive.getMetadata().contains("Made-up tiles"));
        final List<Expected> all = TestReaders.expected();
        assertEquals(1, all.stream().filter(Expected::isHole).count());
        for (Expected tile : all) {
            final byte[] bytes = archive.readTile(tile.zoom(), tile.x(), tile.y()).bytes();
            if (tile.isHole()) {
                assertNull(bytes);
            } else {
                assertEquals("WEBP", new String(bytes, 8, 4));
            }
        }
        // outside the area, and at a zoom without tiles
        assertNull(archive.readTile(15, 0, 0).bytes());
        assertNull(archive.readTile(3, 4, 2).bytes());
        assertNull(archive.readTile(18, 1, 1).bytes());
    }

    @Test
    void directoriesAreReadOnce() throws Exception {
        final MemoryReader reader = raster();
        final PmtilesArchive archive = new PmtilesArchive(reader);
        assertEquals(1, reader.requests);
        final Expected tile = TestReaders.expected().get(0);
        archive.readTile(tile.zoom(), tile.x(), tile.y());
        assertEquals(3, reader.requests, "the leaf and the tile");
        archive.readTile(tile.zoom(), tile.x(), tile.y());
        assertEquals(4, reader.requests, "only the tile");
        final Expected hole = TestReaders.expected().stream().filter(Expected::isHole).findAny().orElseThrow();
        archive.readTile(hole.zoom(), hole.x(), hole.y());
        final int before = reader.requests;
        archive.readTile(hole.zoom(), hole.x(), hole.y());
        assertEquals(before, reader.requests, "an empty place needs no request");
    }

    @Test
    void aReplacedFileIsReadAnew() throws Exception {
        final MemoryReader reader = raster();
        final PmtilesArchive archive = new PmtilesArchive(reader);
        final AtomicInteger changes = new AtomicInteger();
        archive.setChangeListener(changes::incrementAndGet);
        final Expected tile = TestReaders.expected().get(5);
        final byte[] image = archive.readTile(tile.zoom(), tile.x(), tile.y()).bytes();

        // the same tiles, but all of them lie 1000 bytes further on
        final byte[] old = reader.file;
        final byte[] moved = new byte[old.length + 1000];
        final int tiles = (int) archive.getHeader().tileOffset();
        System.arraycopy(old, 0, moved, 0, tiles);
        System.arraycopy(old, tiles, moved, tiles + 1000, old.length - tiles);
        java.nio.ByteBuffer.wrap(moved).order(java.nio.ByteOrder.LITTLE_ENDIAN).putLong(56, tiles + 1000L);
        reader.file = moved;
        reader.tag = "two";

        final PmtilesArchive.TileData after = archive.readTile(tile.zoom(), tile.x(), tile.y());
        assertArrayEquals(image, after.bytes());
        assertEquals("two", after.tag());
        assertEquals("two", archive.getTag());
        assertEquals(1, changes.get());
    }

    @Test
    void aFileThatWasCutOffIsReported() throws Exception {
        final MemoryReader reader = raster();
        final PmtilesArchive archive = new PmtilesArchive(reader);
        final Expected last = TestReaders.expected().stream().filter(e -> e.zoom() == 15 && !e.isHole())
                .reduce((a, b) -> b).orElseThrow();
        assertNotNull(archive.readTile(last.zoom(), last.x(), last.y()).bytes());
        reader.file = Arrays.copyOf(reader.file, reader.file.length - 10);
        assertTrue(assertThrows(PmtilesException.class, () -> archive.readTile(last.zoom(), last.x(), last.y()))
                .getMessage().contains("ends too early"));
    }

    /** The server answers with 416 then. The file is the same, so nothing may be told about a replaced one. */
    @Test
    void aFileThatEndsBeforeATileIsReported() throws Exception {
        final MemoryReader reader = raster();
        final PmtilesArchive archive = new PmtilesArchive(reader);
        final AtomicInteger changes = new AtomicInteger();
        archive.setChangeListener(changes::incrementAndGet);
        reader.file = Arrays.copyOf(reader.file, (int) archive.getHeader().tileOffset());
        final Expected tile = TestReaders.expected().get(5);
        for (int i = 0; i < 2; i++) {
            assertTrue(assertThrows(PmtilesException.class, () -> archive.readTile(tile.zoom(), tile.x(), tile.y()))
                    .getMessage().contains("ends too early"));
        }
        assertEquals(0, changes.get());
    }

    /** Servers behind one address that name the same file differently */
    @Test
    void aTagThatChangesAllTheTimeIsNoEndlessLoop() throws Exception {
        final byte[] file = raster().file;
        final AtomicInteger requests = new AtomicInteger();
        final PmtilesArchive archive = new PmtilesArchive((offset, length) -> new RangeReader.Range(
                Arrays.copyOfRange(file, (int) offset, (int) Math.min(file.length, offset + length)),
                "tag" + requests.incrementAndGet()));
        final AtomicInteger changes = new AtomicInteger();
        archive.setChangeListener(changes::incrementAndGet);
        for (int i = 0; i < 5; i++) {
            assertThrows(PmtilesException.class, () -> archive.readTile(15, 17079, 11457));
        }
        assertEquals(1, changes.get());
    }

    @Test
    void impossiblePositionsAreReported() throws Exception {
        final MemoryReader reader = raster();
        java.nio.ByteBuffer.wrap(reader.file).order(java.nio.ByteOrder.LITTLE_ENDIAN).putLong(8, Long.MAX_VALUE);
        assertThrows(PmtilesException.class, () -> new PmtilesArchive(reader));
    }

    @Test
    void beyondTheEdgeOfTheWorldIsNothing() throws Exception {
        final PmtilesArchive archive = new PmtilesArchive(raster());
        assertNull(archive.readTile(10, -1, 5).bytes());
        assertNull(archive.readTile(10, 5, 1024).bytes());
    }

    @Test
    void otherCompressionsAreReported() throws Exception {
        final MemoryReader reader = raster();
        reader.file[97] = 4;
        assertTrue(assertThrows(PmtilesException.class, () -> new PmtilesArchive(reader)).getMessage().contains("gzip"));
    }
}
