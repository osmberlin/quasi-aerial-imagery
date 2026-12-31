// License: GPL. For details, see LICENSE file.
package org.openstreetmap.josm.plugins.pmtilesimagery.archive;

import static org.junit.jupiter.api.Assertions.assertArrayEquals;
import static org.junit.jupiter.api.Assertions.assertEquals;
import static org.junit.jupiter.api.Assertions.assertThrows;
import static org.junit.jupiter.api.Assertions.assertTrue;

import java.io.IOException;
import java.io.OutputStream;
import java.net.InetAddress;
import java.net.InetSocketAddress;
import java.net.URI;
import java.util.Arrays;

import org.junit.jupiter.api.AfterEach;
import org.junit.jupiter.api.BeforeAll;
import org.junit.jupiter.api.BeforeEach;
import org.junit.jupiter.api.Test;
import org.openstreetmap.josm.spi.preferences.Config;
import org.openstreetmap.josm.spi.preferences.MemoryPreferences;
import org.openstreetmap.josm.tools.Http1Client;
import org.openstreetmap.josm.tools.HttpClient;

import com.sun.net.httpserver.HttpExchange;
import com.sun.net.httpserver.HttpServer;

/** JOSM's HTTP client against a small server on this computer */
class HttpRangeReaderTest {
    private static final byte[] FILE = new byte[1000];

    private HttpServer server;
    private boolean ranges = true;
    private int errorStatus;
    private String etag = "\"abc\"";
    private String modified;

    @BeforeAll
    static void josm() {
        Config.setPreferencesInstance(new MemoryPreferences());
        HttpClient.setFactory(Http1Client::new);
        for (int i = 0; i < FILE.length; i++) {
            FILE[i] = (byte) (i % 251);
        }
    }

    @BeforeEach
    void start() throws IOException {
        server = HttpServer.create(new InetSocketAddress(InetAddress.getLoopbackAddress(), 0), 0);
        server.createContext("/", this::answer);
        server.start();
    }

    @AfterEach
    void stop() {
        server.stop(0);
    }

    private void answer(HttpExchange exchange) throws IOException {
        final String[] range = exchange.getRequestHeaders().getFirst("Range").substring("bytes=".length()).split("-");
        final int from = Integer.parseInt(range[0]);
        final int to = Math.min(FILE.length, Integer.parseInt(range[1]) + 1);
        if (etag != null) {
            exchange.getResponseHeaders().add("ETag", etag);
        }
        if (modified != null) {
            exchange.getResponseHeaders().add("Last-Modified", modified);
        }
        try (exchange; OutputStream out = exchange.getResponseBody()) {
            if (errorStatus != 0) {
                exchange.sendResponseHeaders(errorStatus, -1);
            } else if (!ranges) {
                exchange.sendResponseHeaders(200, FILE.length);
                out.write(FILE);
            } else if (from >= FILE.length) {
                exchange.sendResponseHeaders(416, -1);
            } else {
                exchange.getResponseHeaders().add("Content-Range", "bytes " + from + "-" + (to - 1) + "/" + FILE.length);
                exchange.sendResponseHeaders(206, to - from);
                out.write(FILE, from, to - from);
            }
        }
    }

    private HttpRangeReader reader() throws IOException {
        return new HttpRangeReader(URI.create("http://localhost:" + server.getAddress().getPort() + "/a.pmtiles").toURL());
    }

    @Test
    void readsARange() throws IOException {
        final RangeReader.Range range = reader().read(300, 20);
        assertArrayEquals(Arrays.copyOfRange(FILE, 300, 320), range.bytes());
        assertEquals("\"abc\"-1000", range.tag());
        assertEquals(10, reader().read(990, 50).bytes().length);
    }

    @Test
    void theTimeSaysMoreThanAWeakTag() throws IOException {
        etag = "W/\"abc\"";
        assertEquals("W/\"abc\"-1000", reader().read(0, 5).tag());
        modified = "Thu, 01 Jan 1970 00:00:07 GMT";
        assertEquals("7000-1000", reader().read(0, 5).tag());
    }

    @Test
    void withoutBothOnlyTheSizeIsKnown() throws IOException {
        etag = null;
        assertEquals(RangeReader.ONLY_SIZE + "1000", reader().read(0, 5).tag());
    }

    @Test
    void aServerWithoutRangesIsReported() {
        ranges = false;
        assertTrue(assertThrows(PmtilesException.class, () -> reader().read(10, 5)).getMessage().contains("range requests"));
    }

    @Test
    void anErrorStatusIsReported() {
        errorStatus = 404;
        assertEquals(404, assertThrows(HttpStatusException.class, () -> reader().read(10, 5)).getStatus());
    }

    @Test
    void aFileThatGotShorterHasChanged() {
        assertThrows(ArchiveChangedException.class, () -> reader().read(5000, 5));
    }
}
