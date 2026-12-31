// License: GPL. For details, see LICENSE file.
package org.openstreetmap.josm.plugins.pmtilesimagery.layer;

import static org.junit.jupiter.api.Assertions.assertEquals;
import static org.junit.jupiter.api.Assertions.assertFalse;
import static org.junit.jupiter.api.Assertions.assertTrue;

import java.io.File;
import java.nio.file.Files;
import java.nio.file.Path;
import java.util.Arrays;
import java.util.Map;
import java.util.concurrent.CompletableFuture;
import java.util.concurrent.TimeUnit;

import org.apache.commons.jcs3.access.behavior.ICacheAccess;
import org.junit.jupiter.api.BeforeAll;
import org.junit.jupiter.api.BeforeEach;
import org.junit.jupiter.api.Test;
import org.junit.jupiter.api.io.TempDir;
import org.openstreetmap.gui.jmapviewer.Tile;
import org.openstreetmap.gui.jmapviewer.interfaces.TileLoaderListener;
import org.openstreetmap.josm.data.cache.BufferedImageCacheEntry;
import org.openstreetmap.josm.data.cache.JCSCacheManager;
import org.openstreetmap.josm.data.imagery.TileJobOptions;
import org.openstreetmap.josm.plugins.pmtilesimagery.WebpForTests;
import org.openstreetmap.josm.plugins.pmtilesimagery.archive.TestReaders;
import org.openstreetmap.josm.plugins.pmtilesimagery.archive.TestReaders.Expected;
import org.openstreetmap.josm.spi.preferences.Config;
import org.openstreetmap.josm.spi.preferences.IBaseDirectories;
import org.openstreetmap.josm.spi.preferences.MemoryPreferences;

/** Through JOSM's queue and cache */
class PmtilesTileLoaderTest {
    private static final Expected TILE = TestReaders.expected().stream().filter(t -> !t.isHole()).reduce((a, b) -> b).orElseThrow();

    private ICacheAccess<String, BufferedImageCacheEntry> cache;

    @BeforeAll
    static void folders(@TempDir Path folder) {
        Config.setBaseDirectoriesProvider(new IBaseDirectories() {
            @Override
            public File getPreferencesDirectory(boolean createIfMissing) {
                return folder.toFile();
            }

            @Override
            public File getUserDataDirectory(boolean createIfMissing) {
                return folder.toFile();
            }

            @Override
            public File getCacheDirectory(boolean createIfMissing) {
                return folder.toFile();
            }
        });
    }

    @BeforeEach
    void josm() {
        Config.setPreferencesInstance(new MemoryPreferences());
        WebpForTests.register();
        cache = JCSCacheManager.getCache("pmtiles-test", 100, 0, null);
        cache.clear();
    }

    /** What a layer has */
    private final class Loaded implements TileLoaderListener {
        final PmtilesTileSource source;
        final PmtilesTileLoader loader;
        CompletableFuture<Boolean> finished;

        Loaded(Path file) throws Exception {
            final ArchiveInfo info = ArchiveInfo.open(file.toUri());
            source = new PmtilesTileSource(info);
            loader = new PmtilesTileLoader(this, cache, new TileJobOptions(1000, 1000, Map.of(), 0), info.getArchive());
        }

        @Override
        public void tileLoadingFinished(Tile tile, boolean success) {
            finished.complete(success);
        }

        Tile load(int zoom, int x, int y) throws Exception {
            finished = new CompletableFuture<>();
            final Tile tile = new Tile(source, x, y, zoom);
            loader.createTileLoaderJob(tile).submit();
            finished.get(10, TimeUnit.SECONDS);
            return tile;
        }

        Tile load() throws Exception {
            return load(TILE.zoom(), TILE.x(), TILE.y());
        }
    }

    @Test
    void removingOneLayerLeavesTheOthersWorking() throws Exception {
        final Path file = TestReaders.fixture("raster.pmtiles");
        final Loaded first = new Loaded(file);
        final Loaded second = new Loaded(file);
        assertFalse(first.load().hasError());
        first.loader.shutdown();
        cache.clear();
        assertFalse(second.load().hasError());
        assertFalse(new Loaded(file).load().hasError());
    }

    @Test
    void anEmptyPlaceIsNoError() throws Exception {
        final Loaded layer = new Loaded(TestReaders.fixture("raster.pmtiles"));
        final Expected hole = TestReaders.expected().stream().filter(Expected::isHole).findAny().orElseThrow();
        for (Tile tile : new Tile[] {layer.load(hole.zoom(), hole.x(), hole.y()), layer.load(10, -1, 0)}) {
            assertFalse(tile.hasError());
            assertEquals(1, tile.getImage().getWidth());
        }
    }

    @Test
    void aFailedTileCanBeAskedForAgain(@TempDir Path folder) throws Exception {
        final byte[] whole = Files.readAllBytes(TestReaders.fixture("raster.pmtiles"));
        final Path file = Files.write(folder.resolve("a.pmtiles"), whole);
        final Loaded layer = new Loaded(file);
        Files.delete(file);
        assertTrue(layer.load().hasError());
        assertTrue(layer.load().hasError());
        Files.write(file, whole);
        assertFalse(layer.load().hasError());
    }

    @Test
    void aReplacedFileGetsOtherAddresses(@TempDir Path folder) throws Exception {
        final byte[] whole = Files.readAllBytes(TestReaders.fixture("raster.pmtiles"));
        final Path file = Files.write(folder.resolve("a.pmtiles"), whole);
        final Loaded layer = new Loaded(file);
        final String before = layer.source.getTileUrl(TILE.zoom(), TILE.x(), TILE.y());
        layer.load();
        assertEquals(1, cache.getMatching(".*").size());
        // same images, some bytes more at the end
        Files.write(file, Arrays.copyOf(whole, whole.length + 7));
        cache.clear();
        assertFalse(layer.load().hasError());
        assertFalse(before.equals(layer.source.getTileUrl(TILE.zoom(), TILE.x(), TILE.y())));
    }
}
