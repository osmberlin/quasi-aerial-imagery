// License: GPL. For details, see LICENSE file.
package org.openstreetmap.josm.plugins.pmtilesimagery.archive;

import java.io.IOException;

/** An archive cannot be used. The message is written for the user. */
public class PmtilesException extends IOException {
    /** @param message what is wrong, translated */
    public PmtilesException(String message) {
        super(message);
    }

    /**
     * @param message what is wrong, translated
     * @param cause the technical reason
     */
    public PmtilesException(String message, Throwable cause) {
        super(message, cause);
    }
}
