// License: GPL. For details, see LICENSE file.
package org.openstreetmap.josm.plugins.pmtilesimagery.layer;

import static org.openstreetmap.josm.tools.I18n.tr;

import java.awt.Dimension;
import java.io.ByteArrayInputStream;
import java.io.IOException;
import java.io.StringReader;
import java.net.IDN;
import java.net.URI;
import java.net.URISyntaxException;
import java.nio.file.Files;
import java.nio.file.NoSuchFileException;
import java.nio.file.Path;
import java.util.Iterator;
import java.util.Locale;
import java.util.regex.Matcher;
import java.util.regex.Pattern;

import javax.imageio.ImageIO;
import javax.imageio.ImageReader;
import javax.imageio.stream.ImageInputStream;

import org.openstreetmap.josm.data.imagery.ImageryInfo;
import org.openstreetmap.josm.data.imagery.ImageryInfo.ImageryBounds;
import org.openstreetmap.josm.plugins.pmtilesimagery.archive.FileRangeReader;
import org.openstreetmap.josm.plugins.pmtilesimagery.archive.Header;
import org.openstreetmap.josm.plugins.pmtilesimagery.archive.HttpRangeReader;
import org.openstreetmap.josm.plugins.pmtilesimagery.archive.PmtilesArchive;
import org.openstreetmap.josm.plugins.pmtilesimagery.archive.PmtilesException;
import org.openstreetmap.josm.tools.Logging;

import jakarta.json.Json;
import jakarta.json.JsonException;
import jakarta.json.JsonObject;
import jakarta.json.JsonReader;
import jakarta.json.JsonString;

/** An open archive of images, described the way JOSM describes imagery. */
public final class ArchiveInfo extends ImageryInfo {
    private static final int DEFAULT_TILE_SIZE = 256;
    private static final Pattern HOST = Pattern.compile("(?i)(https?://)([^/:?#@]+)(.*)");
    private static final Pattern LINK = Pattern.compile("href=[\"'](https?://[^\"']+)[\"']");

    private final PmtilesArchive archive;
    private final URI address;

    private ArchiveInfo(URI address, PmtilesArchive archive, int tileSize) {
        super(null, address.toString());
        setImageryType(ImageryType.TMS);
        this.address = address;
        this.archive = archive;
        final JsonObject metadata = parse(archive.getMetadata());
        final String name = text(metadata, "name");
        setName(name.isEmpty() ? fileName(address) : name);
        description = text(metadata, "description");
        final String attribution = text(metadata, "attribution");
        if (!attribution.isEmpty()) {
            setAttributionText(plainText(attribution));
            final Matcher link = LINK.matcher(attribution);
            if (link.find()) {
                setAttributionLinkURL(link.group(1));
            }
        }
        setTileSize(tileSize);
        takeZoomsAndArea();
    }

    /** From the header, again after the file was replaced */
    void takeZoomsAndArea() {
        final Header header = archive.getHeader();
        // 0 means "not said" to JOSM, the tile source knows it too
        setDefaultMinZoom(header.minZoom());
        setDefaultMaxZoom(header.maxZoom());
        setBounds(!header.hasBounds() ? null : new ImageryBounds(String.format(Locale.ROOT, "%.7f,%.7f,%.7f,%.7f",
                header.minLat(), header.minLon(), header.maxLat(), header.maxLon()), ","));
    }

    /** Whether a file that replaced the first one can go on in the same layer. Reads a tile. */
    boolean stillFits() {
        if (!archive.getHeader().tileType().isImage()) {
            return false;
        }
        final byte[] tile;
        try {
            tile = archive.readFirstTile();
        } catch (IOException e) {
            // that says nothing about the kind of file
            Logging.warn(e);
            return true;
        }
        try {
            return tileSize(archive, tile) == getTileSize();
        } catch (IOException e) {
            Logging.warn(e);
            return false;
        }
    }

    /** Map libraries show the attribution as HTML, JOSM draws plain text */
    static String plainText(String html) {
        return html.replaceAll("<[^>]*>", "").replace("&copy;", "\u00a9").replace("&nbsp;", " ")
                .replace("&quot;", "\"").replace("&#39;", "'").replace("&amp;", "&").trim();
    }

    /**
     * Opens an archive. Reads from the disk or the network, so not for the event thread.
     * @param address an http, https or file address
     * @return the description, with the open archive
     * @throws IOException when it cannot be shown; the message is written for the user
     */
    public static ArchiveInfo open(URI address) throws IOException {
        final PmtilesArchive archive;
        if (isFile(address)) {
            try {
                archive = new PmtilesArchive(new FileRangeReader(Path.of(address)));
            } catch (NoSuchFileException e) {
                throw new PmtilesException(tr("The file {0} does not exist.", e.getFile()), e);
            }
        } else {
            archive = new PmtilesArchive(new HttpRangeReader(address.toURL()));
        }
        final Header header = archive.getHeader();
        if (!header.tileType().isImage()) {
            throw new PmtilesException(tr("This PMTiles file has no images: its tiles are of the type {0}. "
                    + "Vector tiles are shown by the plugin \"pmtiles\".", header.tileType().getLabel()));
        }
        return new ArchiveInfo(address, archive, tileSize(archive, archive.readFirstTile()));
    }

    /**
     * Makes an address of what a person typed: a web address, a file address or a path.
     * @param text the input
     * @return the address
     * @throws PmtilesException when it is none of them
     */
    public static URI addressOf(String text) throws PmtilesException {
        String value = text.trim();
        // as MapLibre and other tools write it
        if (value.startsWith("pmtiles://")) {
            value = value.substring("pmtiles://".length());
        }
        if (value.startsWith("~/")) {
            value = System.getProperty("user.home") + value.substring(1);
        }
        try {
            if (value.matches("(?i)(https?|file):.*")) {
                final URI uri = URI.create(new URI(asciiHost(value).replace(" ", "%20")).toASCIIString());
                if (isFile(uri)) {
                    return Path.of(uri).toUri();
                }
                if (uri.getRawAuthority() != null) {
                    return uri;
                }
            } else if (!value.isEmpty() && Files.exists(Path.of(value))) {
                return Path.of(value).toAbsolutePath().toUri();
            }
        } catch (URISyntaxException | IllegalArgumentException e) {
            throw new PmtilesException(tr("\"{0}\" is neither a web address nor a file.", text), e);
        }
        throw new PmtilesException(tr("\"{0}\" is neither a web address nor a file.", text));
    }

    /** Umlauts in the name of a server are written in another way than those in a path */
    private static String asciiHost(String address) {
        final Matcher matcher = HOST.matcher(address);
        return matcher.matches() ? matcher.group(1) + IDN.toASCII(matcher.group(2)) + matcher.group(3) : address;
    }

    private static boolean isFile(URI address) {
        return "file".equalsIgnoreCase(address.getScheme());
    }

    /** The header does not say how large the tiles are, so one is looked at. That also shows whether Java can read them. */
    private static int tileSize(PmtilesArchive archive, byte[] tile) throws IOException {
        final Dimension size = imageSize(tile);
        if (size == null) {
            throw new PmtilesException(tr("The images in this PMTiles file ({0}) cannot be read.",
                    archive.getHeader().tileType().getLabel()));
        }
        // a tiny first tile is a placeholder for an empty one
        return size.width == size.height && size.width >= DEFAULT_TILE_SIZE ? size.width : DEFAULT_TILE_SIZE;
    }

    private static Dimension imageSize(byte[] image) throws IOException {
        try (ImageInputStream in = ImageIO.createImageInputStream(new ByteArrayInputStream(image))) {
            final Iterator<ImageReader> readers = ImageIO.getImageReaders(in);
            if (!readers.hasNext()) {
                return null;
            }
            final ImageReader reader = readers.next();
            try {
                reader.setInput(in);
                return new Dimension(reader.getWidth(0), reader.getHeight(0));
            } finally {
                reader.dispose();
            }
        }
    }

    private static JsonObject parse(String metadata) {
        try (JsonReader reader = Json.createReader(new StringReader(metadata.isBlank() ? "{}" : metadata))) {
            return reader.readObject();
        } catch (JsonException e) {
            // it only gives the name
            Logging.warn(e);
            return JsonObject.EMPTY_JSON_OBJECT;
        }
    }

    private static String text(JsonObject metadata, String key) {
        return metadata.get(key) instanceof JsonString value ? value.getString().trim() : "";
    }

    private static String fileName(URI address) {
        final String path = address.getPath();
        return path.substring(path.lastIndexOf('/') + 1).replaceFirst("(?i)\\.pmtiles$", "");
    }

    /** @return the open archive */
    public PmtilesArchive getArchive() {
        return archive;
    }

    /** @return where it lies */
    public URI getAddress() {
        return address;
    }

    // the archive is what makes two of them equal, and it is one object per layer
    @Override
    public boolean equals(Object other) {
        return this == other;
    }

    @Override
    public int hashCode() {
        return System.identityHashCode(this);
    }
}
