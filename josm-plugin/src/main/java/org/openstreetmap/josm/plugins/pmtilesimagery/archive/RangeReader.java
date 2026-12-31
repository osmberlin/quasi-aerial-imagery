// License: GPL. For details, see LICENSE file.
package org.openstreetmap.josm.plugins.pmtilesimagery.archive;

import java.io.IOException;

/** Reads parts of one file, wherever it lies. Safe to use from several threads. */
public interface RangeReader {
    /** How a tag starts when nothing but the size of the file is known, so another file can have the same */
    String ONLY_SIZE = "size-";

    /**
     * Some bytes of the file
     * @param bytes the bytes, fewer than asked for when the file ends before
     * @param tag names the state of the file (its ETag or time, and its size)
     */
    record Range(byte[] bytes, String tag) {
    }

    /**
     * Reads a range.
     * @param offset the first byte
     * @param length how many bytes
     * @return the bytes and the state of the file they are from
     * @throws IOException when the range cannot be read
     */
    Range read(long offset, int length) throws IOException;
}
