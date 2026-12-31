// License: GPL. For details, see LICENSE file.
package org.openstreetmap.josm.plugins.pmtilesimagery.archive;

import java.io.IOException;
import java.io.UncheckedIOException;
import java.net.URISyntaxException;
import java.nio.file.Files;
import java.nio.file.Path;
import java.util.List;
import java.util.stream.Stream;

/** The fixtures, and a reader that counts. */
public final class TestReaders {
    private TestReaders() {
    }

    /** A line of raster.txt */
    public record Expected(int zoom, int x, int y, int red, int green, int blue) {
        public boolean isHole() {
            return red < 0;
        }
    }

    public static Path fixture(String name) {
        try {
            return Path.of(TestReaders.class.getResource("/pmtiles/" + name).toURI());
        } catch (URISyntaxException e) {
            throw new IllegalStateException(e);
        }
    }

    public static List<Expected> expected() {
        try (Stream<String> lines = Files.lines(fixture("raster.txt"))) {
            return lines.filter(line -> !line.startsWith("#")).map(line -> {
                final int[] n = Stream.of(line.split(" ")).mapToInt(Integer::parseInt).toArray();
                return new Expected(n[0], n[1], n[2], n[3], n[4], n[5]);
            }).toList();
        } catch (IOException e) {
            throw new UncheckedIOException(e);
        }
    }

    /** A file in memory that can be replaced */
    static class MemoryReader implements RangeReader {
        volatile byte[] file;
        volatile String tag = "one";
        int requests;

        MemoryReader(byte[] file) {
            this.file = file;
        }

        @Override
        public synchronized Range read(long offset, int length) throws IOException {
            requests++;
            final byte[] current = file;
            if (offset >= current.length) {
                throw new ArchiveChangedException();
            }
            return new Range(java.util.Arrays.copyOfRange(current, (int) offset,
                    (int) Math.min(current.length, offset + length)), tag);
        }
    }
}
