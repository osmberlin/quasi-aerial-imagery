// License: GPL. For details, see LICENSE file.
package org.openstreetmap.josm.plugins.pmtilesimagery.archive;

import static org.openstreetmap.josm.tools.I18n.tr;

import java.io.IOException;
import java.io.InputStream;
import java.net.HttpURLConnection;
import java.net.URL;

import org.openstreetmap.josm.tools.HttpClient;

/** Reads a file on a web server with range requests, through JOSM's own HTTP client (proxy, certificates, user agent). */
public class HttpRangeReader implements RangeReader {
    private static final int RANGE_NOT_SATISFIABLE = 416;

    private final URL url;

    /** @param url the address of the archive */
    public HttpRangeReader(URL url) {
        this.url = url;
    }

    @Override
    public Range read(long offset, int length) throws IOException {
        final HttpClient.Response response = HttpClient.create(url)
                .setHeader("Range", "bytes=" + offset + '-' + (offset + length - 1))
                // a compressed answer would be a range of other bytes
                .setHeader("Accept-Encoding", "identity")
                .setAccept("*/*")
                .useCache(false)
                .connect();
        final int status = response.getResponseCode();
        if (status == HttpURLConnection.HTTP_OK) {
            // the whole file is on its way: stop here, it can be many gigabytes
            response.disconnect();
            throw new PmtilesException(tr("The server {0} does not support range requests, "
                    + "so parts of the PMTiles file cannot be read. Save the file and open it from the disk.", url.getHost()));
        }
        if (status == RANGE_NOT_SATISFIABLE) {
            response.disconnect();
            throw new ArchiveChangedException();
        }
        if (status != HttpURLConnection.HTTP_PARTIAL) {
            response.disconnect();
            throw new HttpStatusException(status, tr("The server {0} answered with HTTP status {1}.",
                    url.getHost(), Integer.toString(status)));
        }
        final byte[] bytes;
        try (InputStream content = response.getContent()) {
            bytes = content.readNBytes(length);
        }
        return new Range(bytes, tagOf(response));
    }

    /** The ETag, or the time of the last change when the ETag is weak or missing. And the size, if a server has neither. */
    private static String tagOf(HttpClient.Response response) {
        final String etag = response.getHeaderField("ETag");
        final long modified = response.getLastModified();
        // "bytes 0-99/1234"
        final String range = response.getHeaderField("Content-Range");
        final String size = range == null ? "" : range.substring(range.lastIndexOf('/') + 1);
        if (etag != null && (modified == 0 || !etag.startsWith("W/"))) {
            return etag + '-' + size;
        }
        return modified == 0 ? ONLY_SIZE + size : modified + "-" + size;
    }
}
