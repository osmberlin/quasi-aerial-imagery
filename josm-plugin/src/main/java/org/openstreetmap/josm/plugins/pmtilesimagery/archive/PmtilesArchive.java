// License: GPL. For details, see LICENSE file.
package org.openstreetmap.josm.plugins.pmtilesimagery.archive;

import static org.openstreetmap.josm.tools.I18n.tr;

import java.io.ByteArrayInputStream;
import java.io.EOFException;
import java.io.IOException;
import java.io.InputStream;
import java.nio.charset.StandardCharsets;
import java.util.Arrays;
import java.util.LinkedHashMap;
import java.util.Map;
import java.util.concurrent.CompletableFuture;
import java.util.concurrent.CompletionException;
import java.util.concurrent.TimeUnit;
import java.util.zip.GZIPInputStream;
import java.util.zip.ZipException;

/**
 * An open archive: its header and directories are kept, the tiles are read one by one. Safe to use from several threads.
 * When the file is replaced under the same address, it is read anew once and goes on.
 */
public class PmtilesArchive {
    /** The header and the root directory lie within the first 16 KiB, says the specification */
    private static final int START_LENGTH = 16 * 1024;
    /** A leaf directory is some ten kilobytes; this many are kept */
    private static final int LEAVES_KEPT = 64;
    /** The specification allows chains, but writers make one level; this stops a circle in a damaged file */
    private static final int MAX_DEPTH = 4;
    private static final int NO_COMPRESSION = 1;
    private static final int GZIP = 2;
    /** No directory, metadata or image is this long; a damaged file may say so */
    private static final int MAX_LENGTH = 64 * 1024 * 1024;
    /** Servers behind one address can disagree about the state of the file: not read anew again and again */
    private static final long REOPEN_PAUSE = TimeUnit.SECONDS.toNanos(10);

    /** What was read of one state of the file */
    private record State(Header header, Directory root, byte[] metadata, String tag,
            Map<Long, CompletableFuture<Directory>> leaves) {
    }

    /**
     * A tile
     * @param bytes the image, or null when the archive has none there
     * @param tag the state of the file it is from, as in {@link #getTag()}
     */
    public record TileData(byte[] bytes, String tag) {
    }

    /** One of the two steps to a tile */
    private interface StateFunction<T> {
        T apply(State state) throws IOException;
    }

    private final RangeReader reader;
    private volatile State state;
    /** When the file was last read anew; null when never */
    private Long reopened;
    private volatile Runnable changeListener = () -> { };

    /**
     * Opens an archive: reads its header, root directory and metadata.
     * @param reader reads the file
     * @throws IOException when it cannot be read; the message is written for the user
     */
    public PmtilesArchive(RangeReader reader) throws IOException {
        this.reader = reader;
        this.state = open();
    }

    private State open() throws IOException {
        final RangeReader.Range start = reader.read(0, START_LENGTH);
        final Header header = Header.parse(start.bytes());
        final Directory root = Directory.parse(decompress(
                section(start, header.rootOffset(), header.rootLength()), header.internalCompression()));
        final byte[] metadata = header.metadataLength() == 0 ? new byte[0] : decompress(
                section(start, header.metadataOffset(), header.metadataLength()), header.internalCompression());
        final Map<Long, CompletableFuture<Directory>> leaves = new LinkedHashMap<>(LEAVES_KEPT, 0.75f, true) {
            @Override
            protected boolean removeEldestEntry(Map.Entry<Long, CompletableFuture<Directory>> eldest) {
                return size() > LEAVES_KEPT;
            }
        };
        return new State(header, root, metadata, start.tag(), leaves);
    }

    /** A part of the file, from the start that was already read when it lies there */
    private byte[] section(RangeReader.Range start, long offset, long length) throws IOException {
        if (offset >= 0 && length >= 0 && offset <= start.bytes().length && length <= start.bytes().length - offset) {
            return Arrays.copyOfRange(start.bytes(), (int) offset, (int) (offset + length));
        }
        return read(offset, length, start.tag());
    }

    private byte[] read(long offset, long length, String tag) throws IOException {
        if (offset < 0 || length <= 0 || length > MAX_LENGTH) {
            throw new PmtilesException(tr("The PMTiles file is damaged."));
        }
        final RangeReader.Range range = reader.read(offset, (int) length);
        if (!range.tag().equals(tag)) {
            throw new ArchiveChangedException();
        }
        if (range.bytes().length != length) {
            throw new PmtilesException(tr("The PMTiles file ends too early. Was it copied completely?"));
        }
        return range.bytes();
    }

    private static byte[] decompress(byte[] bytes, int compression) throws IOException {
        switch (compression) {
        case NO_COMPRESSION:
            return bytes;
        case GZIP:
            try (InputStream in = new GZIPInputStream(new ByteArrayInputStream(bytes))) {
                final byte[] result = in.readNBytes(MAX_LENGTH + 1);
                if (result.length > MAX_LENGTH) {
                    throw new PmtilesException(tr("The PMTiles file is damaged."));
                }
                return result;
            } catch (ZipException | EOFException e) {
                throw new PmtilesException(tr("The PMTiles file is damaged."), e);
            }
        default:
            throw new PmtilesException(tr("The PMTiles file is compressed in a way that cannot be read (only gzip can)."));
        }
    }

    /**
     * Reads a tile.
     * @param zoom its zoom
     * @param x its column
     * @param y its row, counted from the north
     * @return the tile
     * @throws IOException when it cannot be read
     */
    public TileData readTile(int zoom, int x, int y) throws IOException {
        final int side = 1 << zoom;
        if (x < 0 || y < 0 || x >= side || y >= side) {
            // JOSM asks beyond the edge of the world when it loads tiles along a track
            return new TileData(null, getTag());
        }
        final long id = TileId.of(zoom, x, y);
        return withState(current -> {
            Directory directory = current.root();
            for (int depth = 0; depth < MAX_DEPTH; depth++) {
                final Directory.Entry entry = directory.find(id);
                if (entry == null) {
                    return new TileData(null, current.tag());
                }
                if (!entry.leaf()) {
                    return new TileData(tile(current, entry), current.tag());
                }
                directory = leaf(current, entry);
            }
            throw new PmtilesException(tr("The PMTiles file is damaged."));
        });
    }

    /**
     * Reads the tile that is listed first, to look at its size and format.
     * @return the image
     * @throws IOException when it cannot be read
     */
    public byte[] readFirstTile() throws IOException {
        return withState(current -> {
            Directory.Entry entry = current.root().first();
            for (int depth = 1; entry.leaf() && depth < MAX_DEPTH; depth++) {
                entry = leaf(current, entry).first();
            }
            return tile(current, entry);
        });
    }

    private byte[] tile(State current, Directory.Entry entry) throws IOException {
        final int compression = current.header().tileCompression();
        // 0 is "not said": images are not compressed again
        return decompress(read(current.header().tileOffset() + entry.offset(), entry.length(), current.tag()),
                compression == 0 ? NO_COMPRESSION : compression);
    }

    /** Several tiles are asked for at once and need the same leaf: it is read by the first, the others wait */
    private Directory leaf(State current, Directory.Entry entry) throws IOException {
        final CompletableFuture<Directory> mine = new CompletableFuture<>();
        final CompletableFuture<Directory> other;
        synchronized (current.leaves()) {
            other = current.leaves().get(entry.offset());
            if (other == null) {
                current.leaves().put(entry.offset(), mine);
            }
        }
        if (other == null) {
            try {
                mine.complete(Directory.parse(decompress(
                        read(current.header().leafOffset() + entry.offset(), entry.length(), current.tag()),
                        current.header().internalCompression())));
            } catch (IOException | RuntimeException | Error e) {
                synchronized (current.leaves()) {
                    // the next tile tries again
                    current.leaves().remove(entry.offset(), mine);
                }
                mine.completeExceptionally(e);
                throw e;
            }
        }
        try {
            return (other == null ? mine : other).join();
        } catch (CompletionException e) {
            if (e.getCause() instanceof IOException reason) {
                // the same one: JOSM decides by its class whether to try again
                throw reason;
            }
            throw new IOException(e.getCause().getMessage(), e);
        }
    }

    private <T> T withState(StateFunction<T> function) throws IOException {
        final State before = state;
        try {
            return function.apply(before);
        } catch (ArchiveChangedException e) {
            return function.apply(reopen(before));
        }
    }

    private State reopen(State old) throws IOException {
        final State next;
        synchronized (this) {
            if (state != old) {
                // another tile was faster
                return state;
            }
            if (reopened != null && System.nanoTime() - reopened < REOPEN_PAUSE) {
                throw new ArchiveChangedException();
            }
            next = open();
            if (next.tag().equals(old.tag())) {
                // it is the same file, and it points beyond its own end
                throw new PmtilesException(tr("The PMTiles file ends too early. Was it copied completely?"));
            }
            reopened = System.nanoTime();
            state = next;
        }
        changeListener.run();
        return next;
    }

    /** @param listener is called, on any thread, after the file was replaced and read anew */
    public void setChangeListener(Runnable listener) {
        changeListener = listener;
    }

    /** @return the header */
    public Header getHeader() {
        return state.header();
    }

    /** @return names the state of the file; changes when it is replaced */
    public String getTag() {
        return state.tag();
    }

    /** @return whether another file under the same address has another tag for sure */
    public boolean isTagReliable() {
        return !getTag().startsWith(RangeReader.ONLY_SIZE);
    }

    /** @return the metadata, a JSON object by the specification; empty when there is none */
    public String getMetadata() {
        return new String(state.metadata(), StandardCharsets.UTF_8);
    }
}
