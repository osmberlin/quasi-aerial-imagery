// License: GPL. For details, see LICENSE file.
package org.openstreetmap.josm.plugins.pmtilesimagery.archive;

import java.io.IOException;
import java.nio.ByteBuffer;
import java.nio.channels.FileChannel;
import java.nio.file.Files;
import java.nio.file.Path;
import java.nio.file.StandardOpenOption;
import java.util.Arrays;

/** Reads a local file. It is opened for each range, so it can be replaced while the layer is shown. */
public class FileRangeReader implements RangeReader {
    private final Path file;

    /** @param file the archive */
    public FileRangeReader(Path file) {
        this.file = file;
    }

    @Override
    public Range read(long offset, int length) throws IOException {
        final String tag = Files.getLastModifiedTime(file).toMillis() + "-" + Files.size(file);
        final ByteBuffer buffer = ByteBuffer.allocate(length);
        try (FileChannel channel = FileChannel.open(file, StandardOpenOption.READ)) {
            while (buffer.hasRemaining() && channel.read(buffer, offset + buffer.position()) >= 0) {
                // read on until the range is full or the file ends
            }
        }
        return new Range(Arrays.copyOf(buffer.array(), buffer.position()), tag);
    }
}
