// License: GPL. For details, see LICENSE file.
package org.openstreetmap.josm.plugins.pmtilesimagery.archive;

import static org.openstreetmap.josm.tools.I18n.tr;

import java.nio.BufferUnderflowException;
import java.nio.ByteBuffer;
import java.util.Arrays;

/** A list of entries, sorted by tile number: each is a run of equal tiles, or points to a leaf directory. */
final class Directory {
    /**
     * Where something lies
     * @param offset position within its section
     * @param length length in bytes
     * @param leaf whether it is a leaf directory, not a tile
     */
    record Entry(long offset, int length, boolean leaf) {
    }

    private final long[] ids;
    private final long[] runs;
    private final int[] lengths;
    private final long[] offsets;

    private Directory(int size) {
        ids = new long[size];
        runs = new long[size];
        lengths = new int[size];
        offsets = new long[size];
    }

    static Directory parse(byte[] bytes) throws PmtilesException {
        final ByteBuffer in = ByteBuffer.wrap(bytes);
        try {
            final long size = varint(in);
            // each entry has at least four bytes
            if (size <= 0 || size > bytes.length / 4) {
                throw new PmtilesException(tr("The PMTiles file is damaged."));
            }
            final Directory result = new Directory((int) size);
            long id = 0;
            for (int i = 0; i < size; i++) {
                id += varint(in);
                result.ids[i] = id;
            }
            for (int i = 0; i < size; i++) {
                result.runs[i] = varint(in);
            }
            for (int i = 0; i < size; i++) {
                result.lengths[i] = Math.toIntExact(varint(in));
            }
            for (int i = 0; i < size; i++) {
                final long offset = varint(in);
                // 0: right behind the entry before
                result.offsets[i] = offset == 0 && i > 0 ? result.offsets[i - 1] + result.lengths[i - 1] : offset - 1;
            }
            return result;
        } catch (BufferUnderflowException | ArithmeticException e) {
            throw new PmtilesException(tr("The PMTiles file is damaged."), e);
        }
    }

    private static long varint(ByteBuffer in) {
        long result = 0;
        for (int shift = 0; shift < Long.SIZE; shift += 7) {
            final byte next = in.get();
            result |= (long) (next & 0x7f) << shift;
            if (next >= 0) {
                return result;
            }
        }
        throw new ArithmeticException("varint too long");
    }

    /**
     * Finds a tile, or the leaf directory it is listed in.
     * @param id the number of the tile
     * @return the entry, or null when the archive has no such tile
     */
    Entry find(long id) {
        int index = Arrays.binarySearch(ids, id);
        if (index < 0) {
            // the last entry before it
            index = -index - 2;
        }
        if (index < 0 || (runs[index] > 0 && id - ids[index] >= runs[index])) {
            return null;
        }
        return entry(index);
    }

    Entry first() {
        return entry(0);
    }

    private Entry entry(int index) {
        return new Entry(offsets[index], lengths[index], runs[index] == 0);
    }
}
