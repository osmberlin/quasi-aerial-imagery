// License: GPL. For details, see LICENSE file.
package org.openstreetmap.josm.plugins.pmtilesimagery.archive;

/** The format of the tiles, in the order of their numbers in the header */
public enum TileType {
    /** not said, or a number this version does not know */
    UNKNOWN("?", false),
    /** Mapbox vector tiles */
    MVT("MVT", false),
    /** PNG */
    PNG("PNG", true),
    /** JPEG */
    JPEG("JPEG", true),
    /** WebP */
    WEBP("WebP", true),
    /** AVIF */
    AVIF("AVIF", true),
    /** MapLibre vector tiles */
    MLT("MLT", false);

    private final String label;
    private final boolean image;

    TileType(String label, boolean image) {
        this.label = label;
        this.image = image;
    }

    /** @return the name for the user */
    public String getLabel() {
        return label;
    }

    /** @return whether the tiles are images */
    public boolean isImage() {
        return image;
    }

    static TileType of(int number) {
        return number < values().length ? values()[number] : UNKNOWN;
    }
}
