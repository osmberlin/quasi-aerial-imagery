// License: GPL. For details, see LICENSE file.
package org.openstreetmap.josm.plugins.pmtilesimagery.layer;

import static org.junit.jupiter.api.Assertions.assertEquals;
import static org.junit.jupiter.api.Assertions.assertFalse;
import static org.junit.jupiter.api.Assertions.assertThrows;
import static org.junit.jupiter.api.Assertions.assertTrue;

import java.awt.image.BufferedImage;
import java.io.ByteArrayInputStream;
import java.net.URI;
import java.nio.file.Files;
import java.nio.file.Path;

import javax.imageio.ImageIO;

import org.junit.jupiter.api.BeforeAll;
import org.junit.jupiter.api.Test;
import org.junit.jupiter.api.io.TempDir;
import org.openstreetmap.josm.plugins.pmtilesimagery.WebpForTests;
import org.openstreetmap.josm.plugins.pmtilesimagery.archive.PmtilesException;
import org.openstreetmap.josm.plugins.pmtilesimagery.archive.TestReaders;
import org.openstreetmap.josm.plugins.pmtilesimagery.archive.TestReaders.Expected;
import org.openstreetmap.josm.spi.preferences.Config;
import org.openstreetmap.josm.spi.preferences.MemoryPreferences;

class ArchiveInfoTest {
    @BeforeAll
    static void josm() {
        Config.setPreferencesInstance(new MemoryPreferences());
        WebpForTests.register();
    }

    @Test
    void takesNameZoomsAndAreaFromTheFile() throws Exception {
        final ArchiveInfo info = ArchiveInfo.open(TestReaders.fixture("raster.pmtiles").toUri());
        assertEquals("Made-up tiles", info.getName());
        assertEquals(10, info.getMinZoom());
        assertEquals(15, info.getMaxZoom());
        assertEquals(512, info.getTileSize());
        assertEquals(7.639, info.getBounds().getMinLon(), 1e-6);
        assertEquals(47.648, info.getBounds().getMaxLat(), 1e-6);
        final PmtilesTileSource source = new PmtilesTileSource(info);
        assertEquals(10, source.getMinZoom());
        assertEquals(15, source.getMaxZoom());
        assertEquals(512, source.getTileSize());
        assertTrue(source.requiresAttribution());
        assertEquals("nobody", source.getAttributionText(0, null, null));
    }

    @Test
    void onlyAnotherKindOfFileDoesNotFit(@TempDir Path folder) throws Exception {
        final byte[] whole = Files.readAllBytes(TestReaders.fixture("raster.pmtiles"));
        final Path file = Files.write(folder.resolve("a.pmtiles"), whole);
        final ArchiveInfo info = ArchiveInfo.open(file.toUri());
        assertTrue(info.stillFits());
        Files.delete(file);
        assertTrue(info.stillFits(), "a file that cannot be read now says nothing");
        java.util.Arrays.fill(whole, (int) info.getArchive().getHeader().tileOffset(), whole.length, (byte) 1);
        Files.write(file, whole);
        assertFalse(info.stillFits());
    }

    @Test
    void theAttributionIsPlainText() {
        assertEquals("\u00a9 A & B", ArchiveInfo.plainText("<a href=\"https://example.org\">&copy; A &amp; B</a>"));
    }

    /** Lossless and lossy WebP: the colour of the left half, and the right half is see-through */
    @Test
    void imagesKeepColourAndTransparency() throws Exception {
        final ArchiveInfo info = ArchiveInfo.open(TestReaders.fixture("raster.pmtiles").toUri());
        for (Expected tile : TestReaders.expected().stream().filter(t -> !t.isHole()).toList()) {
            final BufferedImage image = ImageIO.read(new ByteArrayInputStream(
                    info.getArchive().readTile(tile.zoom(), tile.x(), tile.y()).bytes()));
            final int left = image.getRGB(100, 200);
            assertEquals(255, left >>> 24);
            assertEquals(tile.red(), left >> 16 & 255, 4);
            assertEquals(tile.green(), left >> 8 & 255, 4);
            assertEquals(tile.blue(), left & 255, 4);
            assertEquals(0, image.getRGB(400, 200) >>> 24);
        }
    }

    @Test
    void vectorArchivesAreRefusedWithAHint() {
        final String message = assertThrows(PmtilesException.class,
                () -> ArchiveInfo.open(TestReaders.fixture("vector.pmtiles").toUri())).getMessage();
        assertTrue(message.contains("MVT"));
    }

    @Test
    void unreadableImagesAreReported(@TempDir Path folder) throws Exception {
        final byte[] bytes = Files.readAllBytes(TestReaders.fixture("raster.pmtiles"));
        final int tiles = (int) ArchiveInfo.open(TestReaders.fixture("raster.pmtiles").toUri())
                .getArchive().getHeader().tileOffset();
        java.util.Arrays.fill(bytes, tiles, bytes.length, (byte) 1);
        final Path broken = Files.write(folder.resolve("broken.pmtiles"), bytes);
        assertTrue(assertThrows(PmtilesException.class, () -> ArchiveInfo.open(broken.toUri()))
                .getMessage().contains("WebP"));
    }

    @Test
    void understandsWhatPeopleType(@TempDir Path folder) throws Exception {
        assertEquals(URI.create("https://example.org/a.pmtiles?v=1"), ArchiveInfo.addressOf(" https://example.org/a.pmtiles?v=1 "));
        assertEquals(URI.create("https://example.org/a.pmtiles"), ArchiveInfo.addressOf("pmtiles://https://example.org/a.pmtiles"));
        assertEquals(URI.create("https://xn--mnchen-3ya.example:8080/M%C3%BC.pmtiles"),
                ArchiveInfo.addressOf("https://m\u00fcnchen.example:8080/M\u00fc.pmtiles"));
        assertEquals(URI.create("https://my_server/a.pmtiles"), ArchiveInfo.addressOf("https://my_server/a.pmtiles"));
        final Path file = Files.createFile(folder.resolve("a b.pmtiles"));
        assertEquals(file.toUri(), ArchiveInfo.addressOf(file.toString()));
        final Path umlaut = Files.createFile(folder.resolve("M\u00fcller.pmtiles"));
        assertEquals(umlaut.toUri(), ArchiveInfo.addressOf("file://" + umlaut));
        for (String wrong : new String[] {"file://server/share/a.pmtiles", "file:///a.pmtiles?x", "", "example.org/a.pmtiles", "https://", "ftp://example.org/a.pmtiles", "/no/such/file"}) {
            assertThrows(PmtilesException.class, () -> ArchiveInfo.addressOf(wrong), wrong);
        }
    }

    @Test
    void aMissingFileIsNamed() {
        assertTrue(assertThrows(PmtilesException.class, () -> ArchiveInfo.open(URI.create("file:///no/such.pmtiles")))
                .getMessage().contains("/no/such.pmtiles"));
    }
}
